//! The keys of the embedded-file name tree are in the order of the bytes
//! written to the file (ISO 32000-1 §7.9.6), also for names that are written
//! as UTF-16BE text strings.

mod common;

use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::object::{Object, ObjectRef};
use pdf_oxide::writer::EmbeddedFilesBuilder;
use pdf_oxide::PdfDocument;

/// U+FF5E sorts before U+1F600 by UTF-8 bytes, after it by UTF-16BE bytes.
const FIRST_BY_UTF8: &str = "\u{FF5E}.txt";
const FIRST_BY_UTF16: &str = "\u{1F600}.txt";

fn keys_of(names: &[Object]) -> Vec<Vec<u8>> {
    names
        .iter()
        .step_by(2)
        .map(|k| match k {
            Object::String(b) => b.clone(),
            other => panic!("a name tree key is a string, got {other:?}"),
        })
        .collect()
}

#[test]
fn test_builder_writes_non_ascii_names_in_byte_order() {
    let builder = EmbeddedFilesBuilder::new();
    let refs = vec![
        (FIRST_BY_UTF8.to_string(), ObjectRef::new(20, 0)),
        (FIRST_BY_UTF16.to_string(), ObjectRef::new(21, 0)),
    ];
    let Object::Array(names) = builder.build_names_array(&refs) else {
        panic!("the Names entry is an array");
    };
    let keys = keys_of(&names);
    assert_eq!(keys.len(), 2);
    assert!(keys[0] <= keys[1], "the Names keys are not in byte order: {keys:02X?}");
}

#[test]
fn test_saved_embedded_file_tree_keeps_byte_order_after_reopen() {
    let pdf = common::one_page("BT /F1 12 Tf 72 720 Td (Body) Tj ET");
    let mut editor = DocumentEditor::from_bytes(pdf).expect("open the synthetic file");
    editor
        .embed_file(FIRST_BY_UTF8, b"one".to_vec())
        .expect("embed the first file");
    editor
        .embed_file(FIRST_BY_UTF16, b"two".to_vec())
        .expect("embed the second file");
    let saved = editor.save_to_bytes().expect("save");

    let doc = PdfDocument::from_bytes(saved).expect("reopen the saved file");
    let catalog = doc.catalog().expect("catalog");
    let resolve = |o: &Object| match o {
        Object::Reference(r) => doc.load_object(*r).expect("resolve"),
        other => other.clone(),
    };
    let names = resolve(catalog.as_dict().unwrap().get("Names").expect("/Names"));
    let tree = resolve(
        names
            .as_dict()
            .unwrap()
            .get("EmbeddedFiles")
            .expect("/EmbeddedFiles"),
    );
    let Object::Array(arr) = resolve(tree.as_dict().unwrap().get("Names").expect("leaf /Names"))
    else {
        panic!("the leaf /Names is an array");
    };
    let keys = keys_of(&arr);
    assert_eq!(keys.len(), 2);
    assert!(keys[0] <= keys[1], "the saved keys are not in byte order: {keys:02X?}");
}
