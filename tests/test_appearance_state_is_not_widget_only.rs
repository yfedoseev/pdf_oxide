//! `/AS` belongs to every annotation, and both surfaces honour it.
//!
//! Two defects, one issue, and they are **different mistakes**:
//!
//! - *Parse/render.* `/AS` was read inside `parse_widget_fields`, so a `/Square`
//!   or `/Stamp` whose `/AP /N` is a state subdictionary lost its appearance
//!   state. The renderer's own log line then blamed the file — "the annotation
//!   has no /AS" — when the parser had refused to read it.
//! - *Extract.* `extract_text_from_ap_stream` returned `None` for a dictionary
//!   `/N` unconditionally, with the comment "N must be a reference to a stream".
//!   So **no** state-subdictionary appearance contributed text, for any subtype
//!   including `/Widget`, where the render path works.
//!
//! Table 164 (`pdf.md:26084`) lists `/AS` among the entries "common to all
//! annotation dictionaries", and the table's scope sentence (`pdf.md:26053`)
//! says so in prose: "Table 164 shows the required and optional entries that are
//! **common to all annotation dictionaries**." It is not in Table 188, which
//! holds the widget-specific entries.
//!
//! §12.5.5 (`pdf.md:26333`): "Each entry in the appearance dictionary may
//! contain either a single appearance stream or an *appearance subdictionary*.
//! In the latter case, the subdictionary shall define multiple appearance
//! streams corresponding to different *appearance states* of the annotation."

use pdf_oxide::document::PdfDocument;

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

/// One annotation of `subtype`, whose `/AP /N` is a state subdictionary with a
/// single state `/S1` drawing `APSTATETEXT`. `as_entry` is spliced in verbatim
/// so a test can omit `/AS` entirely.
fn page_with_state_appearance(subtype: &str, as_entry: &str) -> Vec<u8> {
    let ap = b"BT /F1 12 Tf 1 0 0 1 10 10 Tm (APSTATETEXT) Tj ET\n";
    build(&[
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Annots [5 0 R] \
           /Contents 4 0 R >>"
            .to_vec(),
        b"<< /Length 0 >>\nstream\nendstream".to_vec(),
        format!(
            "<< /Type /Annot /Subtype /{subtype} /Rect [20 20 180 180] {as_entry} \
             /AP << /N << /S1 6 0 R >> >> >>"
        )
        .into_bytes(),
        [
            format!(
                "<< /Type /XObject /Subtype /Form /BBox [0 0 160 160] \
                 /Resources << /Font << /F1 7 0 R >> >> /Length {} >>\nstream\n",
                ap.len()
            )
            .into_bytes(),
            ap.to_vec(),
            b"endstream".to_vec(),
        ]
        .concat(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec(),
    ])
}

fn annotation_state(subtype: &str) -> Option<String> {
    let doc =
        PdfDocument::from_bytes(page_with_state_appearance(subtype, "/AS /S1")).expect("open");
    doc.get_annotations(0)
        .ok()?
        .first()
        .and_then(|a| a.appearance_state.clone())
}

fn text_of(subtype: &str, as_entry: &str) -> String {
    let doc = PdfDocument::from_bytes(page_with_state_appearance(subtype, as_entry)).expect("open");
    doc.extract_text(0).unwrap_or_default()
}

#[test]
fn test_as_is_parsed_for_every_subtype() {
    for subtype in ["Square", "Stamp", "Circle", "FreeText"] {
        assert_eq!(
            annotation_state(subtype).as_deref(),
            Some("S1"),
            "/AS is in Table 164's common entries, so /{subtype} must carry it \
             too"
        );
    }
}

#[test]
fn test_widget_still_parses_its_appearance_state() {
    // The control. `/Widget` worked before the parse moved out of
    // `parse_widget_fields`, and must keep working.
    assert_eq!(annotation_state("Widget").as_deref(), Some("S1"));
}

#[test]
fn test_state_subdictionary_appearance_contributes_text() {
    // The second surface. This was broken for /Widget too — the side where the
    // renderer already worked.
    for subtype in ["Widget", "Square", "Stamp"] {
        let got = text_of(subtype, "/AS /S1");
        assert!(
            got.contains("APSTATETEXT"),
            "/{subtype}: a /AP /N state subdictionary selected by /AS must \
             contribute its text; `extract_text_from_ap_stream` returned None \
             for any dictionary /N.\nGot: {got:?}"
        );
    }
}

#[test]
fn test_state_subdictionary_with_no_as_contributes_nothing() {
    // §12.5.5 NOTE 3 blesses displaying nothing when there is no state to
    // select. Extracting nothing is the same answer on this surface — and this
    // is the control that stops the fix becoming "take any stream you find".
    let got = text_of("Square", "");
    assert!(
        !got.contains("APSTATETEXT"),
        "with no /AS there is nothing to select.\nGot: {got:?}"
    );
}

#[test]
fn test_as_naming_a_missing_state_contributes_nothing() {
    // The other half of NOTE 3: an /AS that names a state the subdictionary
    // does not define selects nothing.
    let got = text_of("Square", "/AS /NOTPRESENT");
    assert!(
        !got.contains("APSTATETEXT"),
        "/AS /NOTPRESENT names no stream in /N.\nGot: {got:?}"
    );
}

#[test]
fn test_parse_and_extract_agree_about_a_state_subdictionary() {
    // The differential the analysis calls the durable artefact: it encodes no
    // expected value, only that the two surfaces reach the same conclusion
    // about whether this annotation has a selectable appearance.
    for subtype in ["Widget", "Square", "Stamp", "Circle"] {
        let has_state = annotation_state(subtype).is_some();
        let has_text = text_of(subtype, "/AS /S1").contains("APSTATETEXT");
        assert_eq!(
            has_state, has_text,
            "/{subtype}: the parser says appearance_state={has_state} while the \
             text surface says {has_text}. Four defects in this release were \
             two surfaces disagreeing."
        );
    }
}
