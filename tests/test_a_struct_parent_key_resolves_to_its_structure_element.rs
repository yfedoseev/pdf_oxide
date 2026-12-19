//! Content with a `/StructParent` key, and marked content by its MCID, resolve
//! through the parent tree to the structure element that owns them
//! (ISO 32000-1:2008 §14.7.4.4).

mod tagged_pdf_support;

use pdf_oxide::PdfDocument;
use tagged_pdf_support::{build, Doc};

/// Page 0's content has two marked-content sequences (`/P` MCID 0, `/H1`
/// MCID 1); the parent tree maps the page's `/StructParents` 0 to the array of
/// their elements, and the key 7 (an annotation-like object) to a `/Figure`.
fn page() -> Vec<u8> {
    build(&Doc {
        content: "BT /F1 12 Tf\n\
            /P <</MCID 0>> BDC 1 0 0 1 72 700 Tm (First) Tj EMC\n\
            /H1 <</MCID 1>> BDC 1 0 0 1 72 676 Tm (Second) Tj EMC\nET\n",
        root: "/K [9 0 R] /ParentTree 8 0 R /RoleMap << /Custom /P >>",
        objects: vec![
            (8, "<< /Nums [0 [10 0 R 11 0 R] 7 12 0 R] >>".to_string()),
            (
                9,
                "<< /Type /StructElem /S /Document /P 7 0 R /K [10 0 R 11 0 R 12 0 R] >>"
                    .to_string(),
            ),
            (
                10,
                "<< /Type /StructElem /S /Custom /P 9 0 R /Pg 3 0 R /K 0 /Alt (the first) >>"
                    .to_string(),
            ),
            (11, "<< /Type /StructElem /S /H1 /P 9 0 R /Pg 3 0 R /K 1 >>".to_string()),
            (12, "<< /Type /StructElem /S /Figure /P 9 0 R /Alt (a figure) >>".to_string()),
        ],
        ..Doc::default()
    })
}

#[test]
fn test_a_struct_parent_key_resolves_to_its_structure_element() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let figure = doc
        .structure_element_for_parent_key(7)
        .unwrap()
        .expect("the key 7 leads to an element");
    assert_eq!(figure.struct_type, "Figure");
    assert_eq!(figure.alt.as_deref(), Some("a figure"));
    assert!(doc.structure_element_for_parent_key(99).unwrap().is_none());
}

#[test]
fn test_marked_content_resolves_to_its_structure_element_by_mcid() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let first = doc
        .structure_element_for_content(0, 0)
        .unwrap()
        .expect("mcid 0");
    assert_eq!(first.raw_type, "Custom");
    assert_eq!(first.struct_type, "P", "the role map is followed");
    let second = doc
        .structure_element_for_content(0, 1)
        .unwrap()
        .expect("mcid 1");
    assert_eq!(second.struct_type, "H1");
    assert!(doc.structure_element_for_content(0, 5).unwrap().is_none());
}

#[test]
fn test_a_document_without_a_parent_tree_resolves_nothing() {
    let doc = PdfDocument::from_bytes(build(&Doc {
        content: "BT /F1 12 Tf (x) Tj ET\n",
        root: "/K []",
        ..Doc::default()
    }))
    .expect("open");
    assert!(doc.structure_element_for_parent_key(0).unwrap().is_none());
    assert!(doc.structure_element_for_content(0, 0).unwrap().is_none());
}

#[test]
fn test_a_damaged_entry_of_the_parent_tree_does_not_hide_its_siblings() {
    // The tree's first kids are an object that does not exist and a node
    // whose /Nums is no array; the third holds the key.
    let doc = PdfDocument::from_bytes(build(&Doc {
        content: "BT /F1 12 Tf (x) Tj ET\n",
        root: "/K [9 0 R] /ParentTree 8 0 R",
        objects: vec![
            (8, "<< /Kids [99 0 R 13 0 R 14 0 R] >>".to_string()),
            (9, "<< /Type /StructElem /S /Document /P 7 0 R /K [12 0 R] >>".to_string()),
            (12, "<< /Type /StructElem /S /Figure /P 9 0 R /Alt (kept) >>".to_string()),
            (13, "<< /Limits [5 9] /Nums 5 >>".to_string()),
            (14, "<< /Limits [5 9] /Nums [7 12 0 R] >>".to_string()),
        ],
        ..Doc::default()
    }))
    .expect("open");
    let element = doc
        .structure_element_for_parent_key(7)
        .unwrap()
        .expect("found past the damage");
    assert_eq!(element.struct_type, "Figure");
    assert_eq!(element.alt.as_deref(), Some("kept"));
}
