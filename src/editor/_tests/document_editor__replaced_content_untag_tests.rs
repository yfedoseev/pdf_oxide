use super::*;

/// A tagged page: one `P` element owning MCID 0.
fn tagged_editor() -> DocumentEditor {
    tagged_editor_with("")
}

/// The tagged page, with an XMP packet (object 8) holding `xmp`.
fn tagged_editor_with(xmp: &str) -> DocumentEditor {
    let content = "/P << /MCID 0 >> BDC BT /F1 12 Tf 72 700 Td (Old) Tj ET EMC";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R /StructTreeRoot 6 0 R /MarkInfo << /Marked true >> \
             /Metadata 8 0 R >>"
            .to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
             /Resources << /Font << /F1 5 0 R >> >> /StructParents 0 >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
        "<< /Type /StructTreeRoot /K [7 0 R] >>".to_string(),
        "<< /Type /StructElem /S /P /P 6 0 R /Pg 3 0 R /K 0 >>".to_string(),
        format!(
            "<< /Type /Metadata /Subtype /XML /Length {} >>\nstream\n{xmp}\nendstream",
            xmp.len()
        ),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    pdf.extend_from_slice(b"xref\n0 9\n0000000000 65535 f \n");
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size 9 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    DocumentEditor::from_bytes(pdf).expect("fixture opens")
}

fn paragraph() -> StructureElement {
    use crate::elements::{ContentElement, FontSpec, TextContent, TextStyle};
    StructureElement {
        structure_type: "Document".to_string(),
        bbox: crate::geometry::Rect::new(0.0, 0.0, 612.0, 792.0),
        children: vec![ContentElement::Text(TextContent::new(
            "New",
            crate::geometry::Rect::new(72.0, 700.0, 100.0, 12.0),
            FontSpec::helvetica(12.0),
            TextStyle::default(),
        ))],
        reading_order: Some(0),
        alt_text: None,
        language: None,
    }
}

fn staged_catalog(editor: &DocumentEditor) -> HashMap<String, Object> {
    editor
        .current_object(ObjectRef::new(1, 0))
        .and_then(|c| c.as_dict().cloned())
        .expect("the catalog")
}

/// The replaced content's MCIDs are not the ones the tree names, and the
/// tree is not rebuilt, so the catalog loses the tree and is no longer
/// marked as tagged.
#[test]
fn test_replaced_page_content_drops_the_stale_structure_tree() {
    let mut editor = tagged_editor();
    editor
        .set_page_content(0, paragraph())
        .expect("set content");
    editor.stage_untag_replaced_content().expect("stage");
    let catalog = staged_catalog(&editor);
    assert!(!catalog.contains_key("StructTreeRoot"), "the stale tree is dropped");
    let marked = catalog
        .get("MarkInfo")
        .and_then(|m| m.as_dict())
        .and_then(|m| m.get("Marked"))
        .cloned();
    assert_eq!(marked, Some(Object::Boolean(false)));
}

/// PDF/UA and PDF/A level A need a tagged file: an XMP packet that still
/// claims either once the file is saved untagged is reported.
#[test]
fn test_untagging_reports_a_tagged_conformance_claim() {
    let xmp = "<x:xmpmeta xmlns:x=\"adobe:ns:meta/\"><rdf:RDF><rdf:Description \
                   pdfuaid:part=\"1\" pdfaid:conformance=\"A\"/></rdf:RDF></x:xmpmeta>";
    let mut editor = tagged_editor_with(xmp);
    editor
        .set_page_content(0, paragraph())
        .expect("set content");
    editor.stage_untag_replaced_content().expect("stage");
    let warnings: Vec<String> = editor
        .source
        .structured_warnings()
        .into_iter()
        .map(|w| w.message)
        .collect();
    assert!(
        warnings
            .iter()
            .any(|w| w.contains("PDF/UA") && w.contains("PDF/A level A")),
        "{warnings:?}"
    );
}

/// Without a content replacement the tagged document stays tagged.
#[test]
fn test_untouched_tagged_document_keeps_its_structure_tree() {
    let mut editor = tagged_editor();
    editor.stage_untag_replaced_content().expect("stage");
    let catalog = staged_catalog(&editor);
    assert!(catalog.contains_key("StructTreeRoot"));
}
