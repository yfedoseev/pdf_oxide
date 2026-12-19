//! The name dictionary's other trees are read.
//!
//! ISO 32000-1 §7.7.4 Table 31: besides `/Dests` and `/EmbeddedFiles`, the
//! name dictionary holds `/JavaScript`, `/Pages`, `/Templates`, `/IDS`,
//! `/URLS`, `/AP`, `/AlternatePresentations` and `/Renditions` trees. None
//! were looked up, so a document's document-level JavaScript, for one, could
//! not be listed.

mod common;

use pdf_oxide::names::NameTree;
use pdf_oxide::PdfDocument;

fn pdf() -> Vec<u8> {
    let mut buf = b"%PDF-1.7\n".to_vec();
    let mut off = vec![0usize; 6];
    common::obj(
        &mut buf,
        &mut off,
        1,
        "<< /Type /Catalog /Pages 2 0 R /Names << \
         /JavaScript << /Names [(init) << /S /JavaScript /JS (app.alert\\(1\\)) >> \
                                (zoom) 5 0 R] >> \
         /Templates << /Names [(stamp) 3 0 R] >> >> >>",
    );
    common::obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    common::obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R >>",
    );
    common::stream(&mut buf, &mut off, 4, b"");
    common::obj(&mut buf, &mut off, 5, "<< /S /JavaScript /JS (this.zoom = 200;) >>");
    common::write_xref(&mut buf, &off);
    buf
}

#[test]
fn test_document_level_javascript_is_listed() {
    let doc = PdfDocument::from_bytes(pdf()).unwrap();
    let scripts = doc.document_javascript().unwrap();
    assert_eq!(
        scripts,
        vec![
            ("init".to_string(), "app.alert(1)".to_string()),
            ("zoom".to_string(), "this.zoom = 200;".to_string()),
        ]
    );
}

#[test]
fn test_any_name_tree_is_listed_by_name() {
    let doc = PdfDocument::from_bytes(pdf()).unwrap();
    let templates = doc.name_tree(NameTree::Templates).unwrap();
    assert_eq!(templates.len(), 1);
    assert_eq!(templates[0].0, "stamp");
    assert!(doc.name_tree(NameTree::Renditions).unwrap().is_empty());
}
