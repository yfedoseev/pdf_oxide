//! A full rewrite writes the page tree flat. Each page then keeps what it
//! inherited from the nodes that are no longer in the tree, and its `/Parent`
//! is a node that lists it.

mod common;

use common::{build_pdf_from_objects, stream_body};
use pdf_oxide::document::PdfDocument;
use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::object::{Object, ObjectRef};
use std::collections::HashMap;

/// root `/Pages` (2) -> intermediate `/Pages` (3) holding the page box, the
/// rotation and the resources -> two leaf pages (4, 5) with none of them.
fn three_level_document() -> Vec<u8> {
    build_pdf_from_objects(&[
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 2 >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Pages /Parent 2 0 R /Kids [4 0 R 5 0 R] /Count 2 \
              /MediaBox [0 0 300 400] /Rotate 90 /Resources << /Font << /F1 7 0 R >> >> >>"
                .to_vec(),
        ),
        (4, 0, b"<< /Type /Page /Parent 3 0 R /Contents 6 0 R >>".to_vec()),
        (5, 0, b"<< /Type /Page /Parent 3 0 R /Contents 6 0 R >>".to_vec()),
        (6, 0, stream_body("", b"BT /F1 12 Tf 20 100 Td (hello) Tj ET")),
        (7, 0, b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec()),
    ])
}

fn dict_of(doc: &PdfDocument, r: ObjectRef) -> HashMap<String, Object> {
    doc.load_object(r)
        .unwrap()
        .as_dict()
        .cloned()
        .expect("a dictionary")
}

/// What the page tree says about each leaf walking down from the root: the
/// inheritable entries in force there, and the node that lists the leaf.
struct Leaf {
    page: ObjectRef,
    listed_by: ObjectRef,
    media_box: Option<Object>,
    rotate: Option<Object>,
    resources: Option<Object>,
}

fn walk(
    doc: &PdfDocument,
    node: ObjectRef,
    inherited: &HashMap<String, Object>,
    out: &mut Vec<Leaf>,
) {
    let dict = dict_of(doc, node);
    let mut here = inherited.clone();
    for key in ["MediaBox", "Rotate", "Resources"] {
        if let Some(v) = dict.get(key) {
            here.insert(key.to_string(), doc.resolve_object(v).unwrap());
        }
    }
    for kid in dict.get("Kids").and_then(|k| k.as_array()).expect("Kids") {
        let kid_ref = kid.as_reference().expect("a kid is a reference");
        let kid_dict = dict_of(doc, kid_ref);
        if kid_dict.get("Type").and_then(|t| t.as_name()) == Some("Pages") {
            walk(doc, kid_ref, &here, out);
        } else {
            let mut in_force = here.clone();
            for key in ["MediaBox", "Rotate", "Resources"] {
                if let Some(v) = kid_dict.get(key) {
                    in_force.insert(key.to_string(), doc.resolve_object(v).unwrap());
                }
            }
            out.push(Leaf {
                page: kid_ref,
                listed_by: node,
                media_box: in_force.get("MediaBox").cloned(),
                rotate: in_force.get("Rotate").cloned(),
                resources: in_force.get("Resources").cloned(),
            });
        }
    }
}

fn leaves(doc: &PdfDocument) -> Vec<Leaf> {
    let root = doc
        .catalog()
        .unwrap()
        .as_dict()
        .and_then(|c| c.get("Pages"))
        .and_then(|p| p.as_reference())
        .unwrap();
    let mut out = Vec::new();
    walk(doc, root, &HashMap::new(), &mut out);
    out
}

fn assert_consistent(doc: &PdfDocument) {
    let leaves = leaves(doc);
    assert_eq!(leaves.len(), 2);
    for leaf in &leaves {
        assert_eq!(
            leaf.media_box,
            Some(Object::Array(vec![
                Object::Integer(0),
                Object::Integer(0),
                Object::Integer(300),
                Object::Integer(400)
            ]))
        );
        assert_eq!(leaf.rotate, Some(Object::Integer(90)));
        let fonts = leaf
            .resources
            .as_ref()
            .and_then(|r| r.as_dict())
            .and_then(|r| r.get("Font"))
            .and_then(|f| doc.resolve_object(f).ok())
            .and_then(|f| f.as_dict().cloned())
            .expect("the page still has its font resource");
        assert!(fonts.contains_key("F1"));

        let page = dict_of(doc, leaf.page);
        assert_eq!(
            page.get("Parent").and_then(|p| p.as_reference()),
            Some(leaf.listed_by),
            "a page's /Parent is the node that lists it"
        );
    }
}

#[test]
fn test_full_rewrite_of_nested_page_tree_keeps_inherited_entries_and_parents() {
    let mut editor = DocumentEditor::from_bytes(three_level_document()).unwrap();
    editor.set_title("edited");
    let doc = PdfDocument::from_bytes(editor.save_to_bytes().unwrap()).unwrap();
    assert_eq!(doc.page_count().unwrap(), 2);
    assert_consistent(&doc);
}

#[test]
fn test_full_rewrite_of_nested_page_tree_leaves_no_orphan_page_nodes() {
    let mut editor = DocumentEditor::from_bytes(three_level_document()).unwrap();
    editor.set_title("edited");
    let bytes = editor.save_to_bytes().unwrap();
    let page_nodes = regex::bytes::Regex::new(r"/Type\s*/Pages\b")
        .unwrap()
        .find_iter(&bytes)
        .count();
    assert_eq!(page_nodes, 1, "only the root /Pages node is written");
}

/// A page that sets its own entries keeps them over the inherited ones.
#[test]
fn test_full_rewrite_keeps_a_pages_own_entries_over_inherited_ones() {
    let pdf = build_pdf_from_objects(&[
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Pages /Parent 2 0 R /Kids [4 0 R] /Count 1 /MediaBox [0 0 300 400] /Rotate 90 >>"
                .to_vec(),
        ),
        (
            4,
            0,
            b"<< /Type /Page /Parent 3 0 R /MediaBox [0 0 100 100] /Rotate 0 >>".to_vec(),
        ),
    ]);
    let mut editor = DocumentEditor::from_bytes(pdf).unwrap();
    editor.set_title("edited");
    let doc = PdfDocument::from_bytes(editor.save_to_bytes().unwrap()).unwrap();
    let leaves = leaves(&doc);
    assert_eq!(leaves[0].rotate, Some(Object::Integer(0)));
    assert_eq!(
        leaves[0].media_box,
        Some(Object::Array(vec![
            Object::Integer(0),
            Object::Integer(0),
            Object::Integer(100),
            Object::Integer(100)
        ]))
    );
}

/// An ordinary flat tree is written as it was.
#[test]
fn test_full_rewrite_of_flat_page_tree_is_unchanged() {
    let mut editor = DocumentEditor::from_bytes(common::one_page("0 g")).unwrap();
    editor.set_title("edited");
    let doc = PdfDocument::from_bytes(editor.save_to_bytes().unwrap()).unwrap();
    let leaves = leaves(&doc);
    assert_eq!(leaves.len(), 1);
    let page = dict_of(&doc, leaves[0].page);
    assert_eq!(page.get("Parent").and_then(|p| p.as_reference()), Some(leaves[0].listed_by));
}

/// The leaves are placed by the tree's /Kids, not by their /Parent entry: a
/// leaf whose /Parent names the root (or nothing real) in a nested tree still
/// takes what its ancestors give it.
#[test]
fn test_full_rewrite_places_a_leaf_by_the_tree_not_by_its_parent_entry() {
    let pdf = build_pdf_from_objects(&[
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 2 >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Pages /Parent 2 0 R /Kids [4 0 R 5 0 R] /Count 2 \
              /MediaBox [0 0 300 400] /Rotate 90 /Resources << /Font << /F1 7 0 R >> >> >>"
                .to_vec(),
        ),
        (4, 0, b"<< /Type /Page /Parent 2 0 R /Contents 6 0 R >>".to_vec()),
        (5, 0, b"<< /Type /Page /Parent 99 0 R /Contents 6 0 R >>".to_vec()),
        (6, 0, stream_body("", b"BT /F1 12 Tf 20 100 Td (hello) Tj ET")),
        (7, 0, b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec()),
    ]);
    let mut editor = DocumentEditor::from_bytes(pdf).unwrap();
    editor.set_title("edited");
    let doc = PdfDocument::from_bytes(editor.save_to_bytes().unwrap()).unwrap();
    assert_eq!(doc.page_count().unwrap(), 2);
    assert_consistent(&doc);
}
