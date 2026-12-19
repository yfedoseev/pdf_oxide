//! Markup annotation linkage, review states and trigger events are read.
//!
//! ISO 32000-1 Table 170: a markup annotation's `/Popup`, `/IRT` (the
//! annotation it replies to), `/RT` (reply or group), and Table 171's
//! `/State` and `/StateModel`; Table 164's `/NM`. Table 194: an annotation's
//! `/AA` trigger events, Table 195 a page's, Table 197 the document's, and
//! Table 28 the catalog's `/OpenAction`. None had a read API: the keys
//! survived only in `raw_dict`.

use pdf_oxide::annotation_types::ReplyType;
use pdf_oxide::annotations::{LinkAction, OpenAction};
use pdf_oxide::object::ObjectRef;
use pdf_oxide::PdfDocument;

fn document() -> Vec<u8> {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R /OpenAction << /S /Named /N /LastPage >> \
         /AA << /WC << /S /JavaScript /JS (closing) >> >> >>"
            .to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Annots [4 0 R 5 0 R 6 0 R] \
         /AA << /O << /S /JavaScript /JS (opened) >> >> >>"
            .to_string(),
        "<< /Type /Annot /Subtype /Text /Rect [72 700 90 720] /Contents (Original) /NM (note-1) >>"
            .to_string(),
        "<< /Type /Annot /Subtype /Text /Rect [72 650 90 670] /Contents (Accepted) \
         /IRT 4 0 R /RT /Group /State (Accepted) /StateModel (Review) /Popup 6 0 R \
         /AA << /X << /S /Named /N /FirstPage >> /E << /S /JavaScript /JS (entered) >> >> >>"
            .to_string(),
        "<< /Type /Annot /Subtype /Popup /Rect [100 600 300 700] /Parent 5 0 R >>".to_string(),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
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

#[test]
fn test_markup_linkage_and_review_state_are_read() {
    let doc = PdfDocument::from_bytes(document()).unwrap();
    let annots = doc.get_annotations(0).unwrap();

    assert_eq!(annots[0].name.as_deref(), Some("note-1"));
    assert_eq!(annots[0].in_reply_to, None);
    assert_eq!(annots[0].reply_type, None);

    let reply = &annots[1];
    assert_eq!(reply.in_reply_to, Some(ObjectRef::new(4, 0)));
    assert_eq!(reply.reply_type, Some(ReplyType::Group));
    assert_eq!(reply.state.as_deref(), Some("Accepted"));
    assert_eq!(reply.state_model.as_deref(), Some("Review"));
    assert_eq!(reply.popup, Some(ObjectRef::new(6, 0)));
}

#[test]
fn test_trigger_events_and_open_action_are_read() {
    let doc = PdfDocument::from_bytes(document()).unwrap();
    let annots = doc.get_annotations(0).unwrap();
    assert_eq!(
        annots[1].additional_actions,
        vec![
            ("E".to_string(), LinkAction::JavaScript("entered".to_string())),
            ("X".to_string(), LinkAction::Named("FirstPage".to_string())),
        ]
    );
    assert!(annots[0].additional_actions.is_empty());

    assert_eq!(
        doc.page_additional_actions(0).unwrap(),
        vec![("O".to_string(), LinkAction::JavaScript("opened".to_string()))]
    );
    assert_eq!(
        doc.document_additional_actions().unwrap(),
        vec![("WC".to_string(), LinkAction::JavaScript("closing".to_string()))]
    );
    assert_eq!(
        doc.open_action().unwrap(),
        Some(OpenAction::Action(LinkAction::Named("LastPage".to_string())))
    );
}
