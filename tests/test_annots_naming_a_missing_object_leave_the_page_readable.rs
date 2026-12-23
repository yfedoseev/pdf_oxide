//! `/Annots` naming an object the file does not hold is null (ISO 32000-1
//! §7.3.10): the page has no annotations, and still renders.

mod common;
use common::raw_pdf::{one_page_bodies, raw_pdf, HELVETICA};
use pdf_oxide::PdfDocument;

fn page_with_annots_nowhere() -> PdfDocument {
    let bodies = one_page_bodies(
        "/Resources << >> /Annots 6 0 R",
        "0.2 0.4 0.8 rg 50 50 200 100 re f",
        HELVETICA,
        Vec::new(),
    );
    PdfDocument::from_bytes(raw_pdf(&bodies, 1)).expect("opens")
}

#[test]
fn test_the_page_has_no_annotations_and_the_reader_is_told() {
    let doc = page_with_annots_nowhere();
    assert!(doc.get_annotations(0).expect("reads").is_empty());
    let warnings = doc.structured_warnings();
    assert!(
        warnings
            .iter()
            .any(|w| w.message.contains("/Annots") && w.page == Some(0)),
        "{warnings:?}"
    );
}

#[cfg(feature = "rendering")]
#[test]
fn test_the_page_renders_its_content() {
    use pdf_oxide::rendering::{render_page, RenderOptions};
    let doc = page_with_annots_nowhere();
    let mut options = RenderOptions::with_dpi(72);
    options.render_annotations = true;
    let image = render_page(&doc, 0, &options).expect("renders");
    assert!(!image.data.is_empty());
}

#[test]
fn test_a_damaged_annotation_list_still_stops_a_redaction() {
    use pdf_oxide::editor::DocumentEditor;
    // The table places the object, and its header is damaged: it may hold a
    // redaction, so none is assumed.
    let bodies = one_page_bodies(
        "/Resources << >> /Annots 6 0 R",
        "0 0 9 9 re f",
        HELVETICA,
        vec![b"[<< /Type /Annot /Subtype /Redact /Rect [0 0 9 9] >>]".to_vec()],
    );
    let mut pdf = raw_pdf(&bodies, 0);
    let header = b"6 0 obj";
    let at = pdf.windows(header.len()).position(|w| w == header).unwrap();
    pdf[at..at + header.len()].fill(b'@');
    assert!(PdfDocument::from_bytes(pdf.clone())
        .unwrap()
        .get_annotations(0)
        .is_err());
    let mut editor = DocumentEditor::from_bytes(pdf).unwrap();
    let applied = editor
        .apply_page_redactions(0)
        .and_then(|()| editor.save_to_bytes());
    assert!(applied.is_err(), "saved with the redaction unread");
}
