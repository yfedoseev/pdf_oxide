//! Extraction honours the document's default optional-content configuration.
//!
//! §8.11.2.1 (`pdf.md:15518`): "When a document is first opened by a conforming
//! reader, the groups' states shall be initialized based on the document's
//! default configuration dictionary", and "Content belonging to a group shall
//! be visible when the group is **ON** and invisible when it is **OFF**."
//! Table 101's `/OFF` array names the groups that configuration switches off.
//!
//! **The spec governs visibility, not extraction intent, so the choice is
//! ours** — and the issue is right to say so. A watermark layer that is off
//! should probably not appear in extracted text; a non-default *language* layer
//! that is off may still be what a caller wants.
//!
//! It is decided this way because the alternative was **already recorded as a
//! defect in this crate's own source**. The note on
//! `extract_spans_filtered_with_reading_order` reads: `render_page` honours
//! `/OCProperties/D`, span extraction "treats everything as visible unless the
//! caller names layers", and without the workaround "a default-OFF layer
//! holding a copy of the page contributes a SECOND copy of every word". The
//! crate knew, documented the manual workaround, and shipped the two surfaces
//! disagreeing.
//!
//! **The override is the `_filtered` family**, which takes the caller's set
//! verbatim: passing an empty set extracts everything, including default-off
//! layers. The previous behaviour is still reachable, now deliberately.

use pdf_oxide::document::PdfDocument;
use std::collections::HashSet;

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

/// One page with a marked-content section bound to an OCG, plus an unbound run.
/// `config` is the body of `/OCProperties/D`.
fn page_with_oc(config: &str) -> Vec<u8> {
    let content = "/OC /MC0 BDC\n\
                   BT /F1 12 Tf 1 0 0 1 60 700 Tm (HIDDENLAYER) Tj ET\n\
                   EMC\n\
                   BT /F1 12 Tf 1 0 0 1 60 650 Tm (VISIBLE) Tj ET\n";
    build(&[
        format!(
            "<< /Type /Catalog /Pages 2 0 R \
             /OCProperties << /OCGs [6 0 R] /D << {config} >> >> >>"
        )
        .into_bytes(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
           /Resources << /Font << /F1 5 0 R >> /Properties << /MC0 6 0 R >> >> \
           /Contents 4 0 R >>"
            .to_vec(),
        format!("<< /Length {} >>\nstream\n{content}endstream", content.len()).into_bytes(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec(),
        b"<< /Type /OCG /Name (Watermark) >>".to_vec(),
    ])
}

fn text(config: &str) -> String {
    let doc = PdfDocument::from_bytes(page_with_oc(config)).expect("open");
    doc.extract_text(0).unwrap_or_default()
}

#[test]
fn test_group_the_default_configuration_turns_off_is_not_extracted() {
    let got = text("/OFF [6 0 R]");
    assert!(
        got.contains("VISIBLE"),
        "premise: content outside the group must still extract.\nGot: {got:?}"
    );
    assert!(
        !got.contains("HIDDENLAYER"),
        "the document's default configuration turns this group off, so its \
         content is invisible (§8.11.2.1) and `render_page` already skips it. \
         Extraction must not disagree.\nGot: {got:?}"
    );
}

#[test]
fn test_group_the_default_configuration_leaves_on_is_extracted() {
    // The control. A build that dropped every marked-content section would pass
    // the test above on its own.
    let got = text("/ON [6 0 R]");
    assert!(
        got.contains("HIDDENLAYER") && got.contains("VISIBLE"),
        "an ON group's content must still extract.\nGot: {got:?}"
    );
}

#[test]
fn test_document_with_no_oc_properties_is_unaffected() {
    // The other control: the common case must not pay for this. A page with no
    // /OCProperties has no default-off set, and nothing may be dropped.
    let content = "BT /F1 12 Tf 1 0 0 1 60 700 Tm (PLAINPAGE) Tj ET\n";
    let pdf = build(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
           /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>"
            .to_vec(),
        format!("<< /Length {} >>\nstream\n{content}endstream", content.len()).into_bytes(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec(),
    ]);
    let doc = PdfDocument::from_bytes(pdf).expect("open");
    let got = doc.extract_text(0).unwrap_or_default();
    assert!(got.contains("PLAINPAGE"), "Got: {got:?}");
}

#[test]
fn test_filtered_api_still_lets_a_caller_see_everything() {
    // The promised override. `extract_text_filtered` takes the caller's set
    // verbatim, so an empty set means "no filtering" — the earlier behaviour,
    // now reached deliberately instead of by default.
    let doc = PdfDocument::from_bytes(page_with_oc("/OFF [6 0 R]")).expect("open");
    let got = doc
        .extract_text_filtered(0, HashSet::new(), HashSet::new())
        .unwrap_or_default();
    assert!(
        got.contains("HIDDENLAYER"),
        "a caller who asks for no layer filtering must get the hidden layer \
         back; otherwise the default is not overridable.\nGot: {got:?}"
    );
}

#[test]
fn test_caller_can_still_exclude_a_group_that_is_on() {
    // And the override works in the other direction: naming an ON group
    // suppresses it, which is what the `_filtered` API was for before this
    // change and must keep doing.
    let doc = PdfDocument::from_bytes(page_with_oc("/ON [6 0 R]")).expect("open");
    let mut excluded = HashSet::new();
    excluded.insert("Watermark".to_string());
    let got = doc
        .extract_text_filtered(0, excluded, HashSet::new())
        .unwrap_or_default();
    assert!(!got.contains("HIDDENLAYER"), "Got: {got:?}");
    assert!(got.contains("VISIBLE"), "Got: {got:?}");
}
