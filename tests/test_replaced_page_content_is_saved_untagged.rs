//! A page whose content is replaced through `set_page_content` gets new
//! marked-content ids, and the structure tree is not rebuilt. The saved file
//! must not keep a tree whose marked-content references name content that is
//! gone, nor claim to be tagged (ISO 32000-1 §14.7.4.2, §14.7.1).

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::elements::{ContentElement, FontSpec, StructureElement, TextContent, TextStyle};
use pdf_oxide::geometry::Rect;
use pdf_oxide::object::Object;
use pdf_oxide::PdfDocument;

/// One tagged page: a `P` element owning MCID 0.
fn tagged_pdf() -> Vec<u8> {
    let mut buf = b"%PDF-1.7\n".to_vec();
    let mut off = vec![0usize; 8];
    obj(
        &mut buf,
        &mut off,
        1,
        "<< /Type /Catalog /Pages 2 0 R /StructTreeRoot 6 0 R /MarkInfo << /Marked true >> >>",
    );
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> /StructParents 0 >>",
    );
    stream(
        &mut buf,
        &mut off,
        4,
        b"/P << /MCID 0 >> BDC BT /F1 12 Tf 72 700 Td (Old) Tj ET EMC",
    );
    obj(
        &mut buf,
        &mut off,
        5,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
    );
    obj(&mut buf, &mut off, 6, "<< /Type /StructTreeRoot /K [7 0 R] >>");
    obj(&mut buf, &mut off, 7, "<< /Type /StructElem /S /P /P 6 0 R /Pg 3 0 R /K 0 >>");
    write_xref(&mut buf, &off);
    buf
}

fn new_paragraph() -> StructureElement {
    StructureElement {
        structure_type: "Document".to_string(),
        bbox: Rect::new(0.0, 0.0, 612.0, 792.0),
        children: vec![ContentElement::Text(TextContent::new(
            "Replaced",
            Rect::new(72.0, 700.0, 100.0, 12.0),
            FontSpec::helvetica(12.0),
            TextStyle::default(),
        ))],
        reading_order: Some(0),
        alt_text: None,
        language: None,
    }
}

fn catalog_of(doc: &PdfDocument) -> std::collections::HashMap<String, Object> {
    doc.catalog()
        .expect("catalog")
        .as_dict()
        .cloned()
        .expect("the catalog is a dictionary")
}

#[test]
fn test_replaced_page_content_saves_without_the_stale_structure_tree() {
    let mut editor = DocumentEditor::from_bytes(tagged_pdf()).expect("open");
    editor
        .set_page_content(0, new_paragraph())
        .expect("replace the content");
    let saved = editor.save_to_bytes().expect("save");

    let doc = PdfDocument::from_bytes(saved).expect("reopen");
    let catalog = catalog_of(&doc);
    assert!(
        !catalog.contains_key("StructTreeRoot"),
        "the tree still names MCID 0 of content that was replaced"
    );
    let marked = catalog.get("MarkInfo").map(|m| match m {
        Object::Reference(r) => doc.load_object(*r).expect("MarkInfo"),
        other => other.clone(),
    });
    let marked = marked
        .as_ref()
        .and_then(|m| m.as_dict())
        .and_then(|m| m.get("Marked"))
        .cloned();
    assert_ne!(marked, Some(Object::Boolean(true)), "the file still claims to be tagged");

    let page = doc.get_page(0).expect("page");
    assert!(
        !page
            .as_dict()
            .expect("page dict")
            .contains_key("StructParents"),
        "the replaced page still points into the parent tree"
    );
}

#[test]
fn test_tagged_document_saved_without_content_change_stays_tagged() {
    let mut editor = DocumentEditor::from_bytes(tagged_pdf()).expect("open");
    let saved = editor.save_to_bytes().expect("save");
    let doc = PdfDocument::from_bytes(saved).expect("reopen");
    assert!(catalog_of(&doc).contains_key("StructTreeRoot"));
}
