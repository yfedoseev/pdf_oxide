//! `extract_pages_to_bytes` writes the pages in the order given, a repeated
//! index repeating its page, whether or not the editor holds pages merged in
//! from another document. With merged pages it returned them in document
//! order and dropped the repeats.
//!
//! A repeated page is a page object of its own: a page tree node has one
//! `/Parent`, so `/Kids` must not name the same page object twice.

mod common;

use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::object::{Object, ObjectRef};
use pdf_oxide::PdfDocument;

fn page(text: &str) -> Vec<u8> {
    common::one_page(&format!("BT /F1 12 Tf 72 700 Td ({text}) Tj ET"))
}

fn page_texts(bytes: &[u8]) -> Vec<String> {
    let doc = PdfDocument::from_bytes(bytes.to_vec()).expect("output parses");
    (0..doc.page_count().expect("page count"))
        .map(|i| doc.extract_text(i).expect("text").trim().to_string())
        .collect()
}

/// The leaf page objects of the page tree, in order, each checked to name
/// the node that lists it as its `/Parent`.
fn leaf_pages(bytes: &[u8]) -> Vec<ObjectRef> {
    fn walk(doc: &PdfDocument, node: ObjectRef, out: &mut Vec<ObjectRef>) {
        let obj = doc.load_object(node).expect("page tree node");
        let dict = obj.as_dict().expect("page tree node is a dictionary");
        match dict.get("Kids").and_then(|k| k.as_array()) {
            Some(kids) => {
                for kid in kids {
                    let kid = kid.as_reference().expect("kid is a reference");
                    let kid_obj = doc.load_object(kid).expect("kid");
                    let parent = kid_obj
                        .as_dict()
                        .and_then(|d| d.get("Parent"))
                        .and_then(|p| p.as_reference());
                    assert_eq!(parent, Some(node), "{kid:?} must name the node listing it");
                    walk(doc, kid, out);
                }
            },
            None => out.push(node),
        }
    }
    let doc = PdfDocument::from_bytes(bytes.to_vec()).expect("output parses");
    let root = doc
        .trailer()
        .as_dict()
        .and_then(|t| t.get("Root"))
        .and_then(|r| r.as_reference())
        .expect("trailer /Root");
    let catalog = doc.load_object(root).expect("catalog");
    let pages = match catalog.as_dict().and_then(|c| c.get("Pages")) {
        Some(Object::Reference(r)) => *r,
        other => panic!("catalog /Pages is not a reference: {other:?}"),
    };
    let mut out = Vec::new();
    walk(&doc, pages, &mut out);
    out
}

fn assert_distinct_page_objects(bytes: &[u8]) {
    let leaves = leaf_pages(bytes);
    let distinct: std::collections::HashSet<ObjectRef> = leaves.iter().copied().collect();
    assert_eq!(
        distinct.len(),
        leaves.len(),
        "a page object is named twice in /Kids: {leaves:?}"
    );
}

#[test]
fn test_extract_pages_after_a_merge_keeps_the_requested_order_and_repeats() {
    let mut editor = DocumentEditor::from_bytes(page("PageZero")).expect("open");
    editor
        .merge_from_bytes(&page("PageOne"))
        .expect("merge one");
    editor
        .merge_from_bytes(&page("PageTwo"))
        .expect("merge two");

    let merged_out = editor.extract_pages_to_bytes(&[2, 0, 2]).expect("extract");
    let texts = page_texts(&merged_out);
    assert_eq!(texts.len(), 3, "pages: {texts:?}");
    assert!(texts[0].contains("PageTwo"), "{texts:?}");
    assert!(texts[1].contains("PageZero"), "{texts:?}");
    assert!(texts[2].contains("PageTwo"), "{texts:?}");
    assert_distinct_page_objects(&merged_out);

    // The same call on an editor opened from the already-merged document,
    // which holds no merged pages.
    let flat = editor.save_to_bytes().expect("save");
    let mut reopened = DocumentEditor::from_bytes(flat).expect("reopen");
    let flat_out = reopened
        .extract_pages_to_bytes(&[2, 0, 2])
        .expect("extract");
    assert_eq!(texts, page_texts(&flat_out));
    assert_distinct_page_objects(&flat_out);
}
