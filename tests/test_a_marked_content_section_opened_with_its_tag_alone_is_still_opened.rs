//! `tag BDC` with no property list is a malformed section opener, and it is
//! still an opener: the tag's meaning holds for the content it encloses, and
//! its `EMC` closes it, not the section around it.
//!
//! ISO 32000-1:2008 §14.6.2 (`tag properties BDC` ... `EMC`), §7.8.2 (an
//! operator's operands precede it), §14.8.2.2 (`/Artifact` marks content that
//! is not part of the document's logical text). Page: thirty lines of body
//! text in an Identity-H font, then an `/Artifact BDC` section holding a layer
//! of other text. Opened with its tag alone, the section marks that layer as
//! an artifact exactly as one opened with a property list does, and the body
//! before it stays real content. A section skipped for its missing property
//! list let the layer through as content, and its `EMC` ended nothing.

mod common;

use common::scripts::type0_page_from_stream;
use pdf_oxide::document::PdfDocument;

const LAYER: &str = "表现形式可以加快开发人员修改";

fn page(opener: &str) -> PdfDocument {
    let mut c = String::from("BT /F1 9 Tf\n");
    for k in 0..30 {
        c.push_str(&format!(
            "1 0 0 1 60 {} Tm \u{27E8}Body line {k} of the article\u{27E9} Tj\n",
            740 - 16 * k
        ));
    }
    c.push_str("ET\n");
    c.push_str(opener);
    c.push_str("\nBT /F1 9 Tf\n");
    for k in 0..30 {
        c.push_str(&format!("1 0 0 1 60 {} Tm \u{27E8}{LAYER}\u{27E9} Tj\n", 740 - 16 * k));
    }
    c.push_str("ET\nEMC\n");
    PdfDocument::from_bytes(type0_page_from_stream(&c, false)).unwrap()
}

/// Which spans of the page are marked as artifacts, by their text.
fn artifact_flags(doc: &PdfDocument) -> Vec<(String, bool)> {
    doc.extract_spans(0)
        .unwrap()
        .into_iter()
        .filter(|s| !s.text.trim().is_empty())
        .map(|s| (s.text, s.artifact_type.is_some()))
        .collect()
}

#[test]
fn test_a_section_opened_with_its_tag_alone_marks_what_its_tag_marks() {
    let with_properties = artifact_flags(&page("/Artifact << >> BDC"));
    let tag_only = artifact_flags(&page("/Artifact BDC"));
    assert!(
        with_properties
            .iter()
            .any(|(t, a)| t.contains("表现") && *a),
        "the layer is an artifact: {with_properties:?}"
    );
    assert!(
        with_properties
            .iter()
            .any(|(t, a)| t.contains("Body line 0") && !*a),
        "the body is content: {with_properties:?}"
    );
    assert_eq!(tag_only, with_properties);
}

#[test]
fn test_a_section_opened_with_its_tag_alone_is_reported() {
    let doc = page("/Artifact BDC");
    let _ = doc.extract_text(0).unwrap();
    assert!(
        doc.structured_warnings()
            .iter()
            .any(|w| w.spec_section == Some("7.8.2")
                && w.message.contains("BDC")
                && w.message.contains("tag only")),
        "{:?}",
        doc.structured_warnings()
    );
}
