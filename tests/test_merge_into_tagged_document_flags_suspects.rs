//! Pages that come into a tagged document without any structure behind them
//! (imported from another file, or copies whose parent-tree key is not kept)
//! have their content wrapped in marked content tagged `TagSuspect` with the
//! value `Ordering`, and the catalog's `/MarkInfo` then says `/Suspects true`
//! (the mechanism of the page content order section of the Tagged PDF rules).

mod common;

use common::{build_pdf_from_objects, stream_body};
use pdf_oxide::document::PdfDocument;
use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::object::Object;

fn tagged_document() -> Vec<u8> {
    build_pdf_from_objects(&[
        (
            1,
            0,
            b"<< /Type /Catalog /Pages 2 0 R /StructTreeRoot 6 0 R /MarkInfo << /Marked true >> >>"
                .to_vec(),
        ),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Contents 4 0 R \
              /StructParents 0 >>"
                .to_vec(),
        ),
        (4, 0, stream_body("", b"/P <</MCID 0>> BDC 0 g EMC")),
        (5, 0, b"<< /Type /StructElem /S /P /P 6 0 R /Pg 3 0 R /K 0 >>".to_vec()),
        (
            6,
            0,
            b"<< /Type /StructTreeRoot /K 5 0 R /ParentTree << /Nums [0 [5 0 R]] >> >>".to_vec(),
        ),
    ])
}

fn untagged_document() -> Vec<u8> {
    common::one_page("BT /F1 12 Tf 20 100 Td (imported) Tj ET")
}

fn mark_info(doc: &PdfDocument) -> Option<std::collections::HashMap<String, Object>> {
    let catalog = doc.catalog().unwrap();
    let mark_info = catalog.as_dict()?.get("MarkInfo")?;
    doc.resolve_object(mark_info).ok()?.as_dict().cloned()
}

/// The decoded streams of page `index`'s /Contents, in order.
fn content_streams(doc: &PdfDocument, index: usize) -> Vec<String> {
    let page = doc.get_page(index).unwrap();
    let contents = page.as_dict().unwrap().get("Contents").unwrap().clone();
    let resolved = doc.resolve_object(&contents).unwrap();
    let entries: Vec<Object> = match resolved {
        Object::Array(a) => a,
        _ => vec![contents],
    };
    entries
        .iter()
        .map(|e| {
            let stream = doc.resolve_object(e).unwrap();
            String::from_utf8_lossy(&stream.decode_stream_data().unwrap()).into_owned()
        })
        .collect()
}

fn is_wrapped(streams: &[String]) -> bool {
    streams.len() >= 3
        && streams[0].contains("/TagSuspect")
        && streams[0].contains("/Ordering")
        && streams[0].contains("BDC")
        && streams.last().is_some_and(|s| s.contains("EMC"))
}

#[test]
fn test_import_into_tagged_document_wraps_the_page_in_tag_suspect_content() {
    let mut editor = DocumentEditor::from_bytes(tagged_document()).unwrap();
    assert_eq!(editor.merge_from_bytes(&untagged_document()).unwrap(), 1);
    let doc = PdfDocument::from_bytes(editor.save_to_bytes().unwrap()).unwrap();

    assert_eq!(doc.page_count().unwrap(), 2);
    let imported = doc.get_page(1).unwrap();
    assert!(!imported.as_dict().unwrap().contains_key("StructParents"));
    let streams = content_streams(&doc, 1);
    assert!(is_wrapped(&streams), "{streams:?}");
    assert!(streams.iter().any(|s| s.contains("imported")), "the page's own content stays");

    let mark_info = mark_info(&doc).expect("the catalog keeps /MarkInfo");
    assert_eq!(mark_info.get("Marked"), Some(&Object::Boolean(true)));
    assert_eq!(mark_info.get("Suspects"), Some(&Object::Boolean(true)));
}

#[test]
fn test_wrapping_imported_content_does_not_change_what_it_extracts() {
    let mut editor = DocumentEditor::from_bytes(tagged_document()).unwrap();
    editor.merge_from_bytes(&untagged_document()).unwrap();
    let doc = PdfDocument::from_bytes(editor.save_to_bytes().unwrap()).unwrap();
    let before = PdfDocument::from_bytes(untagged_document())
        .unwrap()
        .extract_text(0)
        .unwrap();
    assert!(before.contains("imported"));
    assert_eq!(doc.extract_text(1).unwrap(), before);
}

#[test]
fn test_duplicate_of_a_tagged_page_is_wrapped_because_it_keeps_no_structure() {
    let mut editor = DocumentEditor::from_bytes(tagged_document()).unwrap();
    editor.duplicate_page(0).unwrap();
    let doc = PdfDocument::from_bytes(editor.save_to_bytes().unwrap()).unwrap();
    assert!(is_wrapped(&content_streams(&doc, 1)), "the copy has no structure parents");
    assert!(!is_wrapped(&content_streams(&doc, 0)), "the original page is left as it was");
    assert!(doc
        .get_page(0)
        .unwrap()
        .as_dict()
        .unwrap()
        .contains_key("StructParents"));
    assert_eq!(mark_info(&doc).unwrap().get("Suspects"), Some(&Object::Boolean(true)));
}

#[test]
fn test_tagged_document_keeps_its_structure_tree() {
    let mut editor = DocumentEditor::from_bytes(tagged_document()).unwrap();
    editor.merge_from_bytes(&untagged_document()).unwrap();
    let doc = PdfDocument::from_bytes(editor.save_to_bytes().unwrap()).unwrap();
    assert!(doc
        .catalog()
        .unwrap()
        .as_dict()
        .unwrap()
        .contains_key("StructTreeRoot"));
}

/// Saving a tagged document without bringing anything in adds no suspects.
#[test]
fn test_save_of_tagged_document_without_import_has_no_suspects() {
    let mut editor = DocumentEditor::from_bytes(tagged_document()).unwrap();
    editor.set_title("edited");
    let doc = PdfDocument::from_bytes(editor.save_to_bytes().unwrap()).unwrap();
    let mark_info = mark_info(&doc).expect("MarkInfo");
    assert_eq!(mark_info.get("Marked"), Some(&Object::Boolean(true)));
    assert!(!mark_info.contains_key("Suspects"));
    assert!(!is_wrapped(&content_streams(&doc, 0)));
}

/// Importing into an untagged document adds no tagging claim and no wrapper.
#[test]
fn test_merge_into_untagged_document_adds_no_mark_info_and_no_wrapper() {
    let mut editor = DocumentEditor::from_bytes(untagged_document()).unwrap();
    editor.merge_from_bytes(&untagged_document()).unwrap();
    let doc = PdfDocument::from_bytes(editor.save_to_bytes().unwrap()).unwrap();
    assert!(mark_info(&doc).is_none());
    assert!(!content_streams(&doc, 1)
        .iter()
        .any(|s| s.contains("TagSuspect")));
}

/// A page with no content has nothing that could be out of order.
#[test]
fn test_import_of_a_page_without_content_into_tagged_document_has_no_suspects() {
    let empty = build_pdf_from_objects(&[
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (3, 0, b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] >>".to_vec()),
    ]);
    let mut editor = DocumentEditor::from_bytes(tagged_document()).unwrap();
    editor.merge_from_bytes(&empty).unwrap();
    let doc = PdfDocument::from_bytes(editor.save_to_bytes().unwrap()).unwrap();
    assert!(!mark_info(&doc).unwrap().contains_key("Suspects"));
}

/// An empty /Contents array, and a reference to an empty stream, are pages
/// without content.
#[test]
fn test_import_of_a_page_whose_content_is_empty_into_tagged_document_has_no_suspects() {
    let empty_array = build_pdf_from_objects(&[
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Contents [] >>".to_vec(),
        ),
    ]);
    let empty_stream = build_pdf_from_objects(&[
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Contents 4 0 R >>".to_vec(),
        ),
        (4, 0, stream_body("", b"")),
    ]);
    for source in [empty_array, empty_stream] {
        let mut editor = DocumentEditor::from_bytes(tagged_document()).unwrap();
        editor.merge_from_bytes(&source).unwrap();
        let doc = PdfDocument::from_bytes(editor.save_to_bytes().unwrap()).unwrap();
        assert!(!mark_info(&doc).unwrap().contains_key("Suspects"));
        let page = doc.get_page(1).unwrap();
        let contents = page.as_dict().unwrap().get("Contents").cloned();
        let wrapped = contents
            .and_then(|c| doc.resolve_object(&c).ok())
            .and_then(|c| c.as_array().map(|a| a.len()))
            .is_some_and(|n| n >= 3);
        assert!(!wrapped, "a page without content is not wrapped");
    }
}
