//! Text state persists across `BT`/`ET` however large the content stream is.
//!
//! ISO 32000-1:2008 §9.3.1 (`docs/spec/pdf.md:17420`):
//!
//! > The text state parameters … **shall persist across** `BT` and `ET`
//! > operators, and their values are retained until changed.
//!
//! A page over 256 KB takes a fast-path prescan that parses each text region in
//! an isolated save/restore wrap, so leading, `Tc`, `Tw` and fill colour were
//! reset at every region boundary. A second region relying on a first region's
//! `TL` stepped by zero and its lines landed on top of each other.
//!
//! ## The assertion is a differential, not an expectation
//!
//! The same logical drawing is built twice: once small, once padded past the
//! 256 KB threshold with comments, which §7.2.3 makes the parser skip. Nothing
//! about the drawing changes — only which parser handles it. So the two must
//! extract to the same text, and the test needs no opinion about what that text
//! should be. An expectation would have to be maintained against every future
//! change to line assembly; this does not.
//!
//! The padding is a run of `%` comment lines. That is deliberate: a comment
//! carries no operator, so if it ever *did* change the output the fault would
//! be the comment handling, not this.
//!
//! ## What is established about the premise, and what is not
//!
//! The gate is `data.len() > 256 * 1024` in
//! `parse_and_execute_text_only` — 262,144 bytes. `LARGE` pads to 400,000, so
//! the large fixture **does** cross it and the small one does not.
//!
//! What is *not* established from an integration test is that
//! `prescan_text_regions` then returns `Some` for this particular stream: it
//! may decline, in which case the large fixture falls back to the sequential
//! walk and this file compares that parser with itself. The threshold is
//! crossed for certain; the branch beyond it is inferred. Anyone strengthening
//! this should assert the branch directly — a counter, or a unit test on
//! `prescan_text_regions` — before trusting it as a gate on the prescan
//! specifically.

use pdf_oxide::PdfDocument;

/// The drawing: region one sets a 30 pt leading and shows a line; region two
/// shows another line after a single `T*`.
///
/// `TL` is text state, so §9.3.1 keeps it across the `ET`/`BT` between them. If
/// it is lost, `T*` steps by zero and both lines share a baseline.
fn document(pad_bytes: usize) -> Vec<u8> {
    let mut content = String::new();
    content.push_str("BT /F1 12 Tf 30 TL 4 Tc 1 0 0 1 72 700 Tm (ALPHA) Tj ET\n");
    // Comment padding: no operators, only length. §7.2.3 — a comment runs to
    // the end of the line and is not part of the content.
    while content.len() < pad_bytes {
        content.push_str("% padding padding padding padding padding padding padding\n");
    }
    content.push_str("BT /F1 12 Tf 1 0 0 1 72 700 Tm T* (BRAVO) Tj ET\n");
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
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec(),
    ];

    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, obj) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        pdf.extend_from_slice(obj);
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

fn text_of(pad: usize) -> String {
    let doc = PdfDocument::from_bytes(document(pad)).expect("fixture parses");
    doc.extract_text(0).expect("extract")
}

/// Comfortably under and comfortably over the 256 KB threshold.
const SMALL: usize = 1_000;
const LARGE: usize = 400_000;

/// **The premise.** Both fixtures must carry both words, or the differential
/// below compares two empty strings and passes on any build.
#[test]
fn test_both_fixtures_extract_both_words() {
    for (name, pad) in [("small", SMALL), ("large", LARGE)] {
        let t = text_of(pad);
        assert!(
            t.contains("ALPHA") && t.contains("BRAVO"),
            "the {name} fixture lost a word: {t:?}"
        );
    }
}

/// The defect: crossing the 256 KB threshold must not change the text.
#[test]
fn test_crossing_the_prescan_threshold_does_not_change_the_text() {
    let small = text_of(SMALL);
    let large = text_of(LARGE);
    assert_eq!(
        small.split_whitespace().collect::<Vec<_>>(),
        large.split_whitespace().collect::<Vec<_>>(),
        "padding the content stream past 256 KB changed the extracted text. \
         Only the parser changed — the drawing is identical and the padding is \
         comments. §9.3.1 makes text state persist across BT/ET, and the \
         fast-path prescan wraps each region in its own save/restore.\n\
         small: {small:?}\nlarge: {large:?}"
    );
    // Lines, not just words: losing `TL` puts both on one baseline, which a
    // word-multiset comparison alone would not see.
    let lines = |s: &str| s.lines().filter(|l| !l.trim().is_empty()).count();
    assert_eq!(
        lines(&small),
        lines(&large),
        "the two fixtures produced different line counts — {} against {}. A \
         lost `TL` steps `T*` by zero and both shows land on one baseline \
        .\nsmall: {small:?}\nlarge: {large:?}",
        lines(&small),
        lines(&large)
    );
}
