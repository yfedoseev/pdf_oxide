//! Merging a page brings that page's objects, its fields, and nothing of the
//! source's other pages.
//!
//! An annotation's `/P` names its page (§12.5.2, Table 164) and a widget's
//! `/Parent` its field (§12.7.3.1). Importing a page followed both: `/P`
//! led back to the source page, its `/Parent` to the source page tree and
//! every page in it, and a field's `/Kids` to its widgets on other pages.
//! The merged widget's field never joined the destination's form, and the
//! page kept a `/StructParents` key into a structure tree that was not
//! merged.

use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::extractors::forms::FormExtractor;
use pdf_oxide::object::Object;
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

/// A three-page source. Page 1 (object 3) has a link whose `/P` names it,
/// and widget `a` of field `group`, whose other widget `b` is on page 3
/// (object 5, which carries the marker `/Leak (PAGE-THREE)`); page 1 also
/// has `/StructParents 0` and the link `/StructParent 1`.
fn source() -> Vec<u8> {
    build(&[
        "<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [8 0 R] >> >>".into(),
        "<< /Type /Pages /Kids [3 0 R 4 0 R 5 0 R] /Count 3 >>".into(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Annots [6 0 R 7 0 R] \
         /StructParents 0 >>"
            .into(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] >>".into(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Annots [9 0 R] \
         /Leak (PAGE-THREE) >>"
            .into(),
        "<< /Type /Annot /Subtype /Link /Rect [10 10 50 30] /P 3 0 R /StructParent 1 \
         /A << /S /URI /URI (http://example.com/) >> >>"
            .into(),
        "<< /Type /Annot /Subtype /Widget /Parent 8 0 R /T (a) /Rect [10 50 90 70] /P 3 0 R >>"
            .into(),
        "<< /FT /Tx /T (group) /Kids [7 0 R 9 0 R] >>".into(),
        "<< /Type /Annot /Subtype /Widget /Parent 8 0 R /T (b) /Rect [10 50 90 70] /P 5 0 R >>"
            .into(),
    ])
}

fn destination() -> Vec<u8> {
    build(&[
        "<< /Type /Catalog /Pages 2 0 R >>".into(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".into(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] >>".into(),
    ])
}

fn merged() -> Vec<u8> {
    let mut editor = DocumentEditor::from_bytes(destination()).unwrap();
    let mut src = PdfDocument::from_bytes(source()).unwrap();
    editor.merge_pages_from_document(&mut src, &[0]).unwrap();
    editor.save_to_bytes().unwrap()
}

#[test]
fn test_other_source_pages_are_not_imported() {
    let out = merged();
    assert!(
        !out.windows(10).any(|w| w == b"PAGE-THREE"),
        "a page that was not merged reached the output"
    );
    assert_eq!(PdfDocument::from_bytes(out).unwrap().page_count().unwrap(), 2);
}

#[test]
fn test_merged_annotation_names_the_merged_page() {
    let doc = PdfDocument::from_bytes(merged()).unwrap();
    // The second page of the flat page tree the editor writes.
    let catalog = doc.catalog().unwrap();
    let pages = doc
        .resolve_object(catalog.as_dict().unwrap().get("Pages").unwrap())
        .unwrap();
    let kids = doc
        .resolve_object(pages.as_dict().unwrap().get("Kids").unwrap())
        .unwrap();
    let page_ref = kids.as_array().unwrap()[1].as_reference().unwrap();
    let annots = doc.get_annotations(1).unwrap();
    let link = annots
        .iter()
        .find(|a| a.subtype.as_deref() == Some("Link"))
        .unwrap();
    let raw = link.raw_dict.as_ref().unwrap();
    assert_eq!(raw.get("P"), Some(&Object::Reference(page_ref)));
    assert!(!raw.contains_key("StructParent"));
    let page = doc.load_object(page_ref).unwrap();
    assert!(!page.as_dict().unwrap().contains_key("StructParents"));
}

#[test]
fn test_merged_widget_joins_the_form() {
    let doc = PdfDocument::from_bytes(merged()).unwrap();
    let names: Vec<String> = FormExtractor::extract_fields(&doc)
        .unwrap()
        .into_iter()
        .map(|f| f.full_name)
        .collect();
    assert!(names.contains(&"group.a".to_string()), "{names:?}");
    assert!(!names.contains(&"group.b".to_string()), "{names:?}");
}
