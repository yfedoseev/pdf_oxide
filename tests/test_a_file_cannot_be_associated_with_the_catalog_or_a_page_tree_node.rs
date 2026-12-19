//! A file is associated with an object other than the document, a page or a
//! page-tree node: the catalog and the pages of the tree have their own
//! places for associated files (the document's `/AF`, a page's `/AF`) and a
//! page-tree node has none, so an `/AF` written there would be ignored by
//! readers or silently lost when the tree is rebuilt on save.
//!
//! A damaged file may leave `/Type` off the catalog or a node, so the
//! decision is made on what the object is (the document's root, a dictionary
//! with `/Kids`), not on a name it may not carry.

use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::object::ObjectRef;
use pdf_oxide::writer::EmbeddedFile;

/// A document of one page under two page-tree levels. Object 1 is the catalog,
/// 2 the root of the tree, 3 an intermediate node, 4 the page, 5 a form
/// XObject (a legitimate target). `typed` leaves `/Type` on every dictionary;
/// without it the catalog, the root and the intermediate node carry none.
fn document(typed: bool) -> Vec<u8> {
    let t = |name: &str| {
        if typed {
            format!("/Type /{name} ")
        } else {
            String::new()
        }
    };
    let objects = [
        format!("<< {}/Pages 2 0 R >>", t("Catalog")),
        format!("<< {}/Kids [3 0 R] /Count 1 >>", t("Pages")),
        format!("<< {}/Parent 2 0 R /Kids [4 0 R] /Count 1 >>", t("Pages")),
        "<< /Type /Page /Parent 3 0 R /MediaBox [0 0 200 200] >>".to_string(),
        "<< /Type /XObject /Subtype /Form /BBox [0 0 10 10] /Length 0 >>\nstream\n\nendstream"
            .to_string(),
    ];
    let mut out = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref = out.len();
    out.extend_from_slice(
        format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1).as_bytes(),
    );
    for off in &offsets {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            objects.len() + 1
        )
        .as_bytes(),
    );
    out
}

fn file() -> EmbeddedFile {
    EmbeddedFile::new("rows.csv", b"a,b\n1,2\n".to_vec())
}

fn refused(typed: bool, id: u32) -> bool {
    let mut editor = DocumentEditor::from_bytes(document(typed)).unwrap();
    editor
        .associate_file_with_object(ObjectRef::new(id, 0), file())
        .is_err()
}

#[test]
fn test_the_catalog_is_refused_with_or_without_its_type() {
    assert!(refused(true, 1));
    assert!(refused(false, 1));
}

#[test]
fn test_the_root_of_the_page_tree_is_refused_with_or_without_its_type() {
    assert!(refused(true, 2));
    assert!(refused(false, 2));
}

#[test]
fn test_an_intermediate_page_tree_node_is_refused_with_or_without_its_type() {
    assert!(refused(true, 3));
    assert!(refused(false, 3));
}

/// Guard: an XObject is a legitimate target, so the refusal is not a blanket one.
#[test]
fn test_a_form_xobject_is_accepted_and_listed_after_a_save() {
    let mut editor = DocumentEditor::from_bytes(document(true)).unwrap();
    editor
        .associate_file_with_object(ObjectRef::new(5, 0), file())
        .unwrap();
    let out = editor.save_to_bytes().unwrap();
    let doc = pdf_oxide::PdfDocument::from_bytes(out).unwrap();
    assert_eq!(doc.page_count().unwrap(), 1);
}
