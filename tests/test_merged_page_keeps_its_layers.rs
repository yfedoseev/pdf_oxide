//! A merged page keeps its optional content groups and their default state.
//!
//! ISO 32000-1 §8.11.4: a document's optional content groups are listed in
//! the catalog's `/OCProperties /OCGs`, and `/D` gives their default state;
//! a group not listed is ignored (§8.11.2.1), so its content shows. Merging
//! copied the pages, and the groups their resources name, but not the
//! source's `/OCProperties`: a layer that was off in the source showed in
//! the merged document.

use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::PdfDocument;

fn build(objects: &[String]) -> Vec<u8> {
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    let n = objects.len() + 1;
    pdf.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

/// A page showing `Body text` and, in the group `Draft` that `/D /OFF`
/// turns off, `Draft mark`.
fn source() -> Vec<u8> {
    let content = "BT /F1 12 Tf 20 200 Td (Body text) Tj ET \
                   /OC /MC0 BDC BT /F1 12 Tf 20 100 Td (Draft mark) Tj ET EMC";
    build(&[
        "<< /Type /Catalog /Pages 2 0 R /OCProperties << /OCGs [6 0 R] \
         /D << /Order [6 0 R] /OFF [6 0 R] >> >> >>"
            .into(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".into(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 300] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> /Properties << /MC0 6 0 R >> >> >>"
            .into(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".into(),
        "<< /Type /OCG /Name (Draft) >>".into(),
    ])
}

/// An empty one-page document with no optional content.
fn destination() -> Vec<u8> {
    build(&[
        "<< /Type /Catalog /Pages 2 0 R >>".into(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".into(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 300] >>".into(),
    ])
}

fn merged() -> PdfDocument {
    let mut editor = DocumentEditor::from_bytes(destination()).unwrap();
    let mut src = PdfDocument::from_bytes(source()).unwrap();
    editor.merge_pages_from_document(&mut src, &[0]).unwrap();
    PdfDocument::from_bytes(editor.save_to_bytes().unwrap()).unwrap()
}

#[test]
fn test_a_layer_off_in_the_source_stays_off() {
    let doc = merged();
    let text = doc.extract_text(1).unwrap();
    assert!(text.contains("Body text"), "{text:?}");
    assert!(!text.contains("Draft mark"), "{text:?}");
}

#[test]
fn test_the_merged_group_is_listed_with_its_state() {
    let doc = merged();
    let oc = doc.optional_content().unwrap().expect("/OCProperties");
    let draft = oc
        .groups
        .iter()
        .find(|g| g.name == "Draft")
        .expect("the merged group is listed");
    assert!(!draft.visible_by_default);
}
