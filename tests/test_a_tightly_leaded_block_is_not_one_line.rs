//! Consecutive lines set tighter than 1.2 em are still consecutive lines.
//!
//! `reorder_same_line_runs` exists to repair one thing: after the row-aware
//! band sort, a glyph sitting slightly off its baseline can land in an
//! adjacent band and be emitted out of x order, so the function collects the
//! spans of a line and restores their left-to-right order.
//!
//! It asked `same_line_threshold` which spans belong to a line. That function
//! answers a *different* question — whether to emit a line break — and is
//! deliberately generous: `max(min_fs * 1.2, max_fs * 0.3)`, i.e. 1.2× the
//! smaller font, so ordinary leading does not split a paragraph. Used to
//! decide line *membership* it declares consecutive lines to be one line
//! wherever a block is set tighter than 1.2 em, and then flat-sorts them by x.
//!
//! Footnote and reference blocks are routinely set tighter than that. On the
//! reported file the footnotes advance about 1.08 em, well inside the
//! tolerance, so every adjacent pair of lines was collected into one run: the
//! next footnote's marker sorted ahead of the previous footnote's short last
//! line, because the marker column lies left of the body column, and one
//! footnote's last line came out inside the next footnote.
//!
//! ## Half an em, and why that number
//!
//! The bound is not invented for this fix. `merge_sub_superscript_spans` and
//! the extractor's baseline snapper both accept a candidate only within
//! `bfs * 0.5` of its base, so a glyph further off the baseline than half an em
//! is not an off-baseline glyph — which is the only thing this function exists
//! to re-order — it is another line. Taken against the **larger** font, so a
//! drop cap or an inline formula beside body text keeps a tolerance
//! proportional to itself.
//!
//! ## No clause
//!
//! §14.8.2.5 NOTE 1 says the notion of a word "is not precisely defined but
//! depends on the purpose for which the text is being processed", and ISO
//! 32000-1 specifies no reading order for untagged content at all. Line
//! membership is our heuristic. What is asserted here is that the answer
//! follows the geometry the page draws, not that any clause requires it.
//!
//! ## Reach
//!
//! The change is on the `extract_text` path. The footnote block is fixed and
//! gated below. A title block of a two-column paper, set one word per run
//! above two columns of authors, is guarded by the synthetic fixtures in
//! `test_differential_text_surfaces.rs`. Two listings from neighbouring
//! newspaper columns fusing on `.md` is a converter-path defect this change
//! cannot reach, since `reorder_same_line_runs` is on the text path only.

use pdf_oxide::PdfDocument;

/// Every glyph 500/1000 em wide, so a run's advance is exactly
/// `chars × 0.5 × size` and the fixtures are placed by arithmetic.
fn build(content: String) -> Vec<u8> {
    let widths = (32u8..=126).map(|_| "500").collect::<Vec<_>>().join(" ");
    let font = format!(
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica \
         /Encoding /WinAnsiEncoding /FirstChar 32 /LastChar 126 /Widths [{widths}] >>"
    );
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
        font.into_bytes(),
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

fn run(text: &str, size: f32, x: f32, y: f32) -> String {
    format!("BT /F1 {size} Tf 1 0 0 1 {x} {y} Tm ({text}) Tj ET\n")
}

const SIZE: f32 = 9.0;
/// The marker column and the body column of a footnote block: markers at
/// the left, the body a marker's width to its right.
const MARKER_X: f32 = 84.0;
const BODY_X: f32 = 98.0;

/// Three footnotes with continuation lines, at `leading` points of pitch.
///
/// Footnote 1's last line is deliberately short: a one-span line whose left
/// edge is the body column, directly above a marker in the narrower marker
/// column. That is the exact shape the flat x-sort inverted.
fn footnote_block(leading: f32) -> Vec<u8> {
    let rows: &[(&str, f32)] = &[
        ("FONE ONEBODY", MARKER_X),
        ("ONECONT", BODY_X),
        ("ONETAIL", BODY_X),
        ("FTWO TWOBODY", MARKER_X),
        ("TWOCONT", BODY_X),
        ("FTHREE THREEBODY", MARKER_X),
        ("THREECONT", BODY_X),
    ];
    let mut c = String::new();
    let mut y = 153.12;
    for (text, x) in rows {
        c.push_str(&run(text, SIZE, *x, y));
        y -= leading;
    }
    build(c)
}

/// The order the tokens must come out in, top to bottom.
const EXPECTED: &[&str] = &[
    "FONE",
    "ONEBODY",
    "ONECONT",
    "ONETAIL",
    "FTWO",
    "TWOBODY",
    "TWOCONT",
    "FTHREE",
    "THREEBODY",
    "THREECONT",
];

/// Where each expected token appears in `text`, in the order it appears.
fn token_order(text: &str) -> Vec<&'static str> {
    let mut found: Vec<(usize, &'static str)> = EXPECTED
        .iter()
        .map(|t| {
            (
                text.find(t)
                    .unwrap_or_else(|| panic!("{t} is missing from the output:\n{text}")),
                *t,
            )
        })
        .collect();
    found.sort_by_key(|(i, _)| *i);
    found.into_iter().map(|(_, t)| t).collect()
}

/// **The control.** At 1.3 em of leading the block always read correctly, so
/// the fixture itself is sound and the assertion below is about the tolerance.
#[test]
fn test_a_loosely_leaded_block_reads_in_order() {
    let doc = PdfDocument::from_bytes(footnote_block(SIZE * 1.3)).expect("opens");
    let text = doc.extract_text(0).expect("extract");
    assert_eq!(
        token_order(&text),
        EXPECTED,
        "a block at 1.3 em of leading must read top to bottom, or this file \
         measures nothing:\n{text}"
    );
}

/// The reported shape: 1.08 em of leading, which is under the 1.2 em the old
/// line-membership test allowed.
#[test]
fn test_a_tightly_leaded_block_reads_in_order() {
    let doc = PdfDocument::from_bytes(footnote_block(9.72)).expect("opens");
    let text = doc.extract_text(0).expect("extract");
    assert_eq!(
        token_order(&text),
        EXPECTED,
        "a block whose lines advance 9.72 pt at 9 pt — 1.08 em, tighter than \
         the 1.2 em `same_line_threshold` allows — had adjacent lines collected \
         into one run and flat-sorted by x, so a short line in the body column \
         came out after the marker beneath it:\n{text}"
    );
}

/// A full-measure line above a two-column author grid reads as one line, not
/// column-major.
///
/// This is a reported shape: the title band spans the measure, the grid beneath it
/// establishes columns, and a vertical cut before a horizontal one puts the
/// top-right of the band after every left-column row.
///
/// **Green on both builds.** The shape no longer fails here, which is why
/// it counts as already fixed rather than fixed by this change.
/// It is kept because it is cheap and the failure mode is severe.
#[test]
fn test_a_full_width_line_above_columns_is_not_cut_into_columns() {
    let mut c = String::new();
    // The title, set as several runs the way a typesetter emits one run per
    // word — which is how a two-column paper's title page sets it.
    for (i, word) in ["TITLEONE", "TITLETWO", "TITLETHREE"].iter().enumerate() {
        c.push_str(&run(word, 18.0, 80.0 + i as f32 * 160.0, 700.0));
    }
    // A two-column grid beneath, tightly leaded.
    for row in 0..4 {
        let y = 660.0 - row as f32 * 11.0;
        c.push_str(&run(&format!("LEFT{row}"), 11.0, 90.0, y));
        c.push_str(&run(&format!("RIGHT{row}"), 11.0, 380.0, y));
    }
    let doc = PdfDocument::from_bytes(build(c)).expect("opens");
    let text = doc.extract_text(0).expect("extract");
    let title_line = text
        .lines()
        .find(|l| l.contains("TITLEONE"))
        .expect("the title is extracted");
    assert!(
        title_line.contains("TITLETWO") && title_line.contains("TITLETHREE"),
        "the full-measure title must stay one line above the grid:\n{text}"
    );
    for row in 0..4 {
        let line = text
            .lines()
            .find(|l| l.contains(&format!("LEFT{row}")))
            .unwrap_or_else(|| panic!("LEFT{row} is missing:\n{text}"));
        assert!(
            line.contains(&format!("RIGHT{row}")),
            "row {row} of the grid must read across, left then right:\n{text}"
        );
    }
}

/// **The guard.** The function's own purpose must survive the narrowing.
///
/// A 7 pt marker three points above a 10 pt line lands in an adjacent row band
/// and is emitted before the line; `reorder_same_line_runs` exists to pull it
/// back into x order. Three points is inside half of a 10 pt em, so it still
/// does. Green on both builds by design — without this the fix would be
/// indistinguishable from deleting the function.
#[test]
fn test_an_off_baseline_marker_is_still_ordered_into_its_line() {
    let mut c = String::new();
    c.push_str(&run("ALPHA", 10.0, 100.0, 400.0));
    c.push_str(&run("Z", 7.0, 125.0, 403.0));
    c.push_str(&run("BETA", 10.0, 132.0, 400.0));
    let doc = PdfDocument::from_bytes(build(c)).expect("opens");
    let text = doc.extract_text(0).expect("extract");
    let (a, z, b) = (
        text.find("ALPHA").expect("ALPHA"),
        text.find('Z').expect("Z"),
        text.find("BETA").expect("BETA"),
    );
    assert!(
        a < z && z < b,
        "an off-baseline marker between two words must be ordered between them; \
         got ALPHA at {a}, Z at {z}, BETA at {b}:\n{text}"
    );
}
