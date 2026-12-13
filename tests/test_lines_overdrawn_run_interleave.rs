//! A value drawn over printed leaders must keep its drawing-order run
//! contiguous in line output.
//!
//! Filled forms paint field values last, over the printed dot leaders:
//! `Address: . . . . .`, then later in the content stream the value on
//! the same baseline. Line assembly sorts a band's words by bbox x only,
//! ignoring the drawing order carried by `TextBlock::sequence`, so the
//! value's words land between the leaders:
//! `Address: . . . . . . 123 . . . Main . . . . . St . .`.
//!
//! Fixture (one Letter page, base-14 Helvetica 12 pt, each string its
//! own BT/ET text object — the filled-form shape):
//! - printed line y = 700: `Address: ` at x = 72, sixteen `.` strings at
//!   x = 130 + 6*i, then `123 Main St` at x = 160, drawn last and
//!   overlapping the leaders;
//! - control line y = 680: eleven leaders, then `42` at x = 210, clear
//!   of the last leader. No overlap, so x order equals drawing order and
//!   the line must read identically before and after any fix.
//!
//! The threshold behavior (sub-point overlaps must not reorder) is
//! pinned by unit tests in `src/layout/clustering.rs`: the extractor
//! fuses same-font adjacent text objects before line assembly, so the
//! integration fixture cannot isolate the noise class.
//!
//! The assertion: the overdrawn run's words stay contiguous after the
//! printed run they overlap. It encodes run-keeping in the default
//! output; if the agreed resolution is an opt-in grouping option instead,
//! this test moves under that option. The control line guards against a
//! vacuous pass and against a fix that reorders non-overlapping lines.

use pdf_oxide::PdfDocument;

fn content_stream() -> Vec<u8> {
    let mut ops = String::new();
    // Printed line: label, sixteen dot leaders as separate text objects,
    // then the value drawn last over them.
    ops.push_str("BT /F1 12 Tf 72 700 Td (Address: ) Tj ET\n");
    for i in 0..16u32 {
        ops.push_str(&format!("BT /F1 12 Tf {} 700 Td (.) Tj ET\n", 130 + 6 * i));
    }
    ops.push_str("BT /F1 12 Tf 160 700 Td (123 Main St) Tj ET\n");
    // Control line: leaders, then a value clear of them (no overlap).
    ops.push_str("BT /F1 12 Tf 72 680 Td (Total:) Tj ET\n");
    for i in 0..11u32 {
        ops.push_str(&format!("BT /F1 12 Tf {} 680 Td (.) Tj ET\n", 130 + 6 * i));
    }
    ops.push_str("BT /F1 12 Tf 210 680 Td (42) Tj ET\n");
    ops.into_bytes()
}

/// Minimal synthetic PDF, built in code: one page, base-14 Helvetica,
/// one text object per string (the shape real filled forms have).
fn overdrawn_leader_pdf() -> Vec<u8> {
    let content = content_stream();
    let objs: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
           /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>"
            .to_vec(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica \
           /Encoding /WinAnsiEncoding >>"
            .to_vec(),
        {
            let mut o = format!("<< /Length {} >>\nstream\n", content.len()).into_bytes();
            o.extend_from_slice(&content);
            o.extend_from_slice(b"\nendstream");
            o
        },
    ];

    let mut out = b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objs.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
    }
    let xref_pos = out.len();
    out.extend_from_slice(format!("xref\n0 {}\n", objs.len() + 1).as_bytes());
    out.extend_from_slice(b"0000000000 65535 f \n");
    for off in offsets {
        out.extend_from_slice(format!("{:010} 00000 n \n", off).as_bytes());
    }
    out.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{}\n%%EOF\n",
            objs.len() + 1,
            xref_pos
        )
        .as_bytes(),
    );
    out
}

#[test]
fn test_overdrawn_run_words_stay_contiguous_in_lines() {
    let pdf = overdrawn_leader_pdf();
    let doc = PdfDocument::from_bytes(pdf).expect("open fixture");
    let lines = doc.extract_text_lines(0).expect("extract_text_lines");

    let dump = || {
        lines
            .iter()
            .map(|ln| {
                (
                    ln.text.clone(),
                    ln.words
                        .iter()
                        .map(|w| (w.text.clone(), w.sequence, w.bbox.x))
                        .collect::<Vec<_>>(),
                )
            })
            .collect::<Vec<_>>()
    };

    // Fixture sanity: every drawn word extracted. A page that extracts
    // nothing would pass vacuously.
    let all_words: Vec<&str> = lines
        .iter()
        .flat_map(|ln| ln.words.iter())
        .map(|w| w.text.as_str())
        .collect();
    for want in ["Address:", "123", "Main", "St", "Total:", "42", "."] {
        assert!(
            all_words.contains(&want),
            "fixture did not extract as designed (missing {want:?}); lines: {:?}",
            dump()
        );
    }

    let line_of = |marker: &str| {
        lines
            .iter()
            .find(|ln| ln.words.iter().any(|w| w.text == marker))
            .unwrap_or_else(|| panic!("no line contains {marker:?}; lines: {:?}", dump()))
    };

    // Positive line: the printed run (label + leaders, x order) then the
    // overdrawn run (`123`, `Main`, `St`), contiguous.
    let pos: Vec<&str> = line_of("Address:")
        .words
        .iter()
        .map(|w| w.text.as_str())
        .collect();
    let mut expected: Vec<&str> = vec!["Address:"];
    expected.extend(std::iter::repeat_n(".", 16));
    expected.extend(["123", "Main", "St"]);
    assert_eq!(
        pos,
        expected,
        "the overdrawn run's words interleave with the printed leaders \
         (x-only band sort; the drawing order carried by `sequence` is \
         ignored); lines: {:?}",
        dump()
    );

    // Control line: no overlap, x order equals drawing order; the fix
    // must leave it untouched.
    let ctrl: Vec<&str> = line_of("Total:")
        .words
        .iter()
        .map(|w| w.text.as_str())
        .collect();
    let mut expected_ctrl: Vec<&str> = vec!["Total:"];
    expected_ctrl.extend(std::iter::repeat_n(".", 11));
    expected_ctrl.push("42");
    assert_eq!(
        ctrl,
        expected_ctrl,
        "control line (value clear of the leaders) does not read in x \
         order — fixture broken; lines: {:?}",
        dump()
    );
}
