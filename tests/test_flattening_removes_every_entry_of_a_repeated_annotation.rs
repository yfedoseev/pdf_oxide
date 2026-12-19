//! An annotation listed twice in `/Annots` is one annotation: flattening
//! paints its appearance once and leaves no entry of it behind, so it is
//! neither drawn twice (baked in and live) nor still interactive.

mod common;

use common::{build_pdf_from_objects, stream_body};
use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::object::Object;
use pdf_oxide::PdfDocument;

fn page_with(annots: &str, annotation: &str) -> Vec<u8> {
    build_pdf_from_objects(&[
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Contents 4 0 R \
                 /Annots [{annots}] >>"
            )
            .into_bytes(),
        ),
        (4, 0, stream_body("", b"0 g")),
        (5, 0, annotation.as_bytes().to_vec()),
        (
            6,
            0,
            stream_body(
                "/Type /XObject /Subtype /Form /BBox [0 0 40 40]",
                b"0 0 0 rg 0 0 40 40 re f",
            ),
        ),
    ])
}

/// How many appearances the flattened page paints, and how many annotations
/// it still lists.
fn flatten(annots: &str, annotation: &str) -> (usize, usize) {
    let mut editor = DocumentEditor::from_bytes(page_with(annots, annotation)).unwrap();
    editor.flatten_all_annotations().unwrap();
    let doc = PdfDocument::from_bytes(editor.save_to_bytes().unwrap()).unwrap();
    let page = doc.get_page(0).unwrap();
    let resolve = |o: &Object| match o {
        Object::Reference(r) => doc.load_object(*r).unwrap(),
        other => other.clone(),
    };
    let resources = resolve(page.as_dict().unwrap().get("Resources").unwrap());
    let xobjects = resources
        .as_dict()
        .and_then(|r| r.get("XObject"))
        .map(resolve)
        .and_then(|x| x.as_dict().cloned())
        .unwrap_or_default();
    let painted = xobjects
        .keys()
        .filter(|k| k.starts_with("FlatAnnot"))
        .count();
    (painted, doc.get_annotations(0).unwrap().len())
}

const SQUARE: &str = "<< /Type /Annot /Subtype /Square /Rect [20 20 60 60] /AP << /N 6 0 R >> >>";
const WIDGET: &str = "<< /Type /Annot /Subtype /Widget /FT /Tx /T (f) /Rect [20 20 60 60] \
                      /AP << /N 6 0 R >> >>";

#[test]
fn test_flattening_a_repeated_annotation_reference_paints_it_once_and_leaves_none() {
    assert_eq!(flatten("5 0 R", SQUARE), (1, 0), "control: listed once");
    assert_eq!(flatten("5 0 R 5 0 R", SQUARE), (1, 0));
    assert_eq!(flatten("5 0 R 5 0 R 5 0 R", SQUARE), (1, 0));
}

#[test]
fn test_flattening_a_widget_listed_twice_leaves_no_widget() {
    assert_eq!(flatten("5 0 R 5 0 R", WIDGET), (1, 0));
}
