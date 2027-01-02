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

/// A page tree that an entry of the page leads to is not merged with it.
#[test]
fn test_a_page_tree_the_page_names_is_merged_as_null() {
    let source = build(&[
        "<< /Type /Catalog /Pages 2 0 R >>".into(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".into(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] \
         /PieceInfo << /App << /Private [2 0 R (kept)] >> >> >>"
            .into(),
    ]);
    let mut editor = DocumentEditor::from_bytes(destination()).unwrap();
    let mut source = PdfDocument::from_bytes(source).unwrap();
    editor.merge_pages_from_document(&mut source, &[0]).unwrap();
    let merged = PdfDocument::from_bytes(editor.save_to_bytes().unwrap()).unwrap();
    let kept = Object::String(b"kept".to_vec());
    assert_eq!(private_of_the_second_page(&merged), Object::Array(vec![Object::Null, kept]));
}

/// The `/Private` data a program keeps in the second page (§14.5).
fn private_of_the_second_page(merged: &PdfDocument) -> Object {
    let page = merged.get_page_for_debug(1).unwrap();
    let entry = |object: &Object, key: &str| object.as_dict().unwrap()[key].clone();
    entry(&entry(&entry(&page, "PieceInfo"), "App"), "Private")
}

/// §7.3.10: a reference to an object that is not in the file is null. Where the
/// table still lists it, at offset 0, the page is merged without it, and told so.
#[test]
fn test_a_listed_object_that_is_not_there_is_merged_as_null_and_reported() {
    use pdf_oxide::extractors::warnings::drain_global_warnings;
    let mut source = build(&[
        "<< /Type /Catalog /Pages 2 0 R >>".into(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".into(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] \
         /PieceInfo << /App << /Private [4 0 R] >> >> >>"
            .into(),
        "(gone)".into(),
    ]);
    blank_out(&mut source, "4 0 obj\n(gone)\nendobj");
    let last_entry = source.windows(7).position(|w| w == b"trailer").unwrap() - 20;
    source[last_entry..last_entry + 10].fill(b'0');

    let mut editor = DocumentEditor::from_bytes(destination()).unwrap();
    let mut source = PdfDocument::from_bytes(source).unwrap();
    let _ = drain_global_warnings();
    editor.merge_pages_from_document(&mut source, &[0]).unwrap();
    let mut warnings = drain_global_warnings();
    warnings.extend(source.structured_warnings());
    let messages: Vec<&str> = warnings.iter().map(|w| w.message.as_str()).collect();
    let told = "merge: 4 0 R is not in the source file; what names it is merged without it";
    assert_eq!(messages, [told]);

    let merged = PdfDocument::from_bytes(editor.save_to_bytes().unwrap()).unwrap();
    assert_eq!(private_of_the_second_page(&merged), Object::Array(vec![Object::Null]));
}

fn blank_out(pdf: &mut [u8], text: &str) {
    let at = pdf.windows(text.len()).position(|w| w == text.as_bytes());
    let at = at.unwrap();
    pdf[at..at + text.len()].fill(b' ');
}

/// How often `text` stands in the saved file, whose streams are not compressed.
fn count(editor: &mut DocumentEditor, text: &str) -> usize {
    let options = pdf_oxide::editor::SaveOptions {
        compress: false,
        ..pdf_oxide::editor::SaveOptions::full_rewrite()
    };
    let out = editor.save_to_bytes_with_options(options).unwrap();
    out.windows(text.len())
        .filter(|w| *w == text.as_bytes())
        .count()
}

/// The values of fields on pages that are left out are not in the file, whether a field
/// above both pages names them or an action on the page does (§12.7.5.2, `/Fields`).
#[test]
fn test_values_of_other_pages_are_not_brought_along() {
    let source = build(&[
        "<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [5 0 R 9 0 R] >> >>".into(),
        "<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 >>".into(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Annots 10 0 R >>".into(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Annots [8 0 R 9 0 R] >>".into(),
        "<< /T (group) /Kids 11 0 R >>".into(),
        "<< /FT /Tx /T (here) /V (VALUE-HERE) /Parent 5 0 R /Subtype /Widget /Rect [0 0 9 9] \
         /A << /S /ResetForm /Fields [6 0 R 9 0 R 12 0 R] >> >>"
            .into(),
        "<< /FT /Tx /T (there) /V (VALUE-THERE) /Parent 5 0 R /Kids [8 0 R] >>".into(),
        "<< /Subtype /Widget /Parent 7 0 R /Rect [0 0 9 9] >>".into(),
        "<< /FT /Tx /T (alone) /V (VALUE-ALONE) /Subtype /Widget /Rect [0 0 9 9] >>".into(),
        "[6 0 R]".into(),
        "[6 0 R 7 0 R]".into(),
        "<< /Type /Annot /Subtype /Widget /V (VALUE-BARE) /Rect [0 0 9 9] >>".into(),
    ]);
    let mut editor = DocumentEditor::from_bytes(destination()).unwrap();
    let mut source = PdfDocument::from_bytes(source).unwrap();
    editor.merge_pages_from_document(&mut source, &[0]).unwrap();
    let counts = ["HERE", "THERE", "ALONE", "BARE"]
        .map(|value| count(&mut editor, &format!("(VALUE-{value})")));
    assert_eq!(counts, [1, 0, 0, 0]);
    let saved = PdfDocument::from_bytes(editor.save_to_bytes().unwrap()).unwrap();
    let fields: Vec<String> = FormExtractor::extract_fields(&saved)
        .unwrap()
        .into_iter()
        .map(|field| field.full_name)
        .collect();
    assert_eq!(fields, ["group.here", "group"]);
}
