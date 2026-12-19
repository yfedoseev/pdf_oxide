//! Text lost to a resource cap is reported, not dropped in silence.
//!
//! `process_xobject` opens with two caps — `MAX_XOBJECT_DEPTH` (10) and
//! `MAX_XOBJECT_DECODES` (500) — and both returned a bare `Ok(())`. Past either
//! one, every remaining form XObject vanished and the caller received a
//! **successful, shorter document** with no way to tell it had been truncated.
//! A form XObject can carry an arbitrary amount of a page's text, so this is
//! among the largest silent-loss sites in the extractor.
//!
//! ISO 32000-1:2008 Annex C (`docs/spec/pdf.md`:41147) is explicit that
//! exceeding a reader's architectural limit is an error condition rather than a
//! silent one — "an error occurs". The clause licenses *having* the limit; what
//! it does not license is quietly returning a wrong result on the far side of
//! it.
//!
//! **The caps are unchanged and that is deliberate.** They bound a recursive
//! `Do` chain and total decode work on a memory-constrained reader; raising
//! them trades a silent truncation for a possible exhaustion. What was wrong is
//! that the loss was unreportable.

use pdf_oxide::document::PdfDocument;

/// A page whose content is a chain of form XObjects `X0 → X1 → … → X{depth-1}`,
/// each invoking the next, with the innermost drawing a word.
///
/// With `depth` past 10 the chain is cut by `MAX_XOBJECT_DEPTH` and the
/// innermost text never reaches the output.
fn nested_xobject_chain(depth: usize) -> Vec<u8> {
    // 1 catalog, 2 pages, 3 page, 4 contents, 5 font, 6.. the chain.
    const FIRST_FORM: usize = 6;
    let mut objs: Vec<Vec<u8>> = Vec::new();

    let xobj_entries: String = (0..depth)
        .map(|i| format!("/X{i} {} 0 R", FIRST_FORM + i))
        .collect::<Vec<_>>()
        .join(" ");

    objs.push(b"<< /Type /Catalog /Pages 2 0 R >>".to_vec());
    objs.push(b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec());
    objs.push(
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 400 400] /Contents 4 0 R \
             /Resources << /Font << /F1 5 0 R >> /XObject << {xobj_entries} >> >> >>"
        )
        .into_bytes(),
    );

    let page_content = b"BT /F1 12 Tf 40 350 Td (Outer page text) Tj ET\n/X0 Do\n".to_vec();
    let mut o4 = format!("<< /Length {} >>\nstream\n", page_content.len()).into_bytes();
    o4.extend_from_slice(&page_content);
    o4.extend_from_slice(b"\nendstream");
    objs.push(o4);

    objs.push(
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_vec(),
    );

    for i in 0..depth {
        // Every level draws a marker, so how deep extraction reached is
        // visible in the output; the last level draws the sentinel.
        // Wrap the baseline so a deep chain stays on the page — a negative y
        // would put the marker outside the MediaBox, where it may legitimately
        // be culled, and the test would then be measuring the cull.
        let y = 40 + (i % 25) * 12;
        let body = if i + 1 < depth {
            format!("BT /F1 9 Tf 40 {y} Td (level{i}) Tj ET\n/X{} Do\n", i + 1)
        } else {
            format!("BT /F1 9 Tf 40 {y} Td (INNERMOST) Tj ET\n")
        };
        let res = if i + 1 < depth {
            format!(
                "<< /Font << /F1 5 0 R >> /XObject << /X{} {} 0 R >> >>",
                i + 1,
                FIRST_FORM + i + 1
            )
        } else {
            "<< /Font << /F1 5 0 R >> >>".to_string()
        };
        let mut o = format!(
            "<< /Type /XObject /Subtype /Form /BBox [0 0 400 400] /Resources {res} \
             /Length {} >>\nstream\n",
            body.len()
        )
        .into_bytes();
        o.extend_from_slice(body.as_bytes());
        o.extend_from_slice(b"\nendstream");
        objs.push(o);
    }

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

fn extract(depth: usize) -> (String, bool) {
    let doc = PdfDocument::from_bytes(nested_xobject_chain(depth)).expect("open fixture");
    let text = doc.extract_text(0).unwrap_or_default();
    let reported = doc
        .structured_warnings()
        .iter()
        .any(|w| w.category.as_str() == "operator_cap_exceeded");
    (text, reported)
}

/// The nesting cap, `TextExtractor::MAX_XOBJECT_DEPTH` in
/// `src/extractors/text.rs`. Not public, so it is restated here; every depth
/// below is expressed relative to it so a change to the cap moves the fixtures
/// with it rather than silently turning a "the cap cut this" premise false.
/// **an earlier report raised it from 10 to 32 and these fixtures were not moved**, which
/// is why `truncated_xobject_chain_is_reported` was passing a 14-deep chain to
/// a 32-deep cap and asserting the innermost text was unreachable.
const CAP: usize = 32;

#[test]
fn test_truncated_xobject_chain_is_reported() {
    // Comfortably past the cap: the innermost text cannot be reached.
    let (text, reported) = extract(CAP + 8);
    assert!(
        !text.contains("INNERMOST"),
        "premise: the cap must actually cut this chain, or the test proves nothing.\n{text}"
    );
    assert!(
        reported,
        "the page is missing text because a cap was hit, and said nothing about it.\n{text}"
    );
}

#[test]
fn test_chain_within_the_cap_is_not_reported() {
    // **The counter-case.** A chain that fits reaches its innermost text and
    // must raise nothing — otherwise the fix is "warn on every page that uses
    // a form XObject", which is worse than silence.
    let (text, reported) = extract(4);
    assert!(
        text.contains("INNERMOST"),
        "a 4-deep chain is well within the cap and must be read in full.\n{text}"
    );
    assert!(!reported, "nothing was lost, so nothing may be reported.\n{text}");
}

#[test]
fn test_diagnostic_does_not_multiply_with_the_number_skipped() {
    // The property is that the count does not scale with how much was dropped.
    // Asserting a literal number instead would pin an incidental fact: the
    // extractor makes more than one pass over a page, each with its own
    // instance and its own once-flag, so the observed count is the number of
    // PASSES and not the number of skipped XObjects. Comparing two depths
    // measures the thing that matters and survives a change to either.
    let count = |depth: usize| {
        let doc = PdfDocument::from_bytes(nested_xobject_chain(depth)).expect("open fixture");
        let _ = doc.extract_text(0);
        doc.structured_warnings()
            .iter()
            .filter(|w| w.category.as_str() == "operator_cap_exceeded")
            .count()
    };
    // Both past the cap, and the second loses six times as much as the first.
    let (few, many) = (count(CAP + 8), count(CAP + 48));
    assert_eq!(
        few, many,
        "the diagnostic multiplied with the amount dropped ({few} vs {many}); past the \
         decode cap a page can skip thousands, and a warning repeated thousands of times \
         is one nobody reads"
    );
    assert!(few > 0, "premise: the cap must be hit at both depths");
}
