//! Setting a choice field's value updates its selected indices.
//!
//! ISO 32000-1 §12.7.4.4, Table 231: `/I` holds the sorted indices into
//! `/Opt` of the selected options, and a reader that honours it selects by
//! index. Setting the value wrote `/V` and left `/I` as it was, so the file
//! said one option in `/V` and another in `/I`.

use pdf_oxide::editor::form_fields::FormFieldValue;
use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::extractors::forms::FormExtractor;
use pdf_oxide::object::Object;
use pdf_oxide::PdfDocument;

/// A list box whose options are `opt`, value `(A)` and `/I [0]`.
fn pdf(opt: &str) -> Vec<u8> {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [4 0 R] >> >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 300] /Annots [4 0 R] >>".to_string(),
        format!(
            "<< /FT /Ch /T (pick) /Opt {opt} /V (A) /I [0] /Type /Annot /Subtype /Widget \
             /Rect [10 10 150 80] /P 3 0 R /DA (/Helv 10 Tf 0 g) >>"
        ),
    ];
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

/// The saved field's `/I`, after setting the value to `value`.
fn selected_after(opt: &str, value: &str) -> Option<Vec<i64>> {
    let mut editor = DocumentEditor::from_bytes(pdf(opt)).unwrap();
    editor
        .set_form_field_value("pick", FormFieldValue::Choice(value.to_string()))
        .unwrap();
    let doc = PdfDocument::from_bytes(editor.save_to_bytes().unwrap()).unwrap();
    let field = FormExtractor::extract_fields(&doc)
        .unwrap()
        .into_iter()
        .find(|f| f.full_name == "pick")
        .unwrap();
    let dict = doc.load_object(field.object_ref.unwrap()).unwrap();
    dict.as_dict().unwrap().get("I").map(|i| match i {
        Object::Array(a) => a.iter().filter_map(Object::as_integer).collect(),
        _ => panic!("/I is not an array: {i:?}"),
    })
}

#[test]
fn test_value_from_plain_options_selects_its_index() {
    assert_eq!(selected_after("[(A) (B) (C)]", "C"), Some(vec![2]));
}

#[test]
fn test_value_matches_an_export_value() {
    // [export display] pairs: /V holds the export value.
    assert_eq!(
        selected_after("[[(a) (Apple)] [(b) (Banana)] [(c) (Cherry)]]", "b"),
        Some(vec![1])
    );
}

#[test]
fn test_value_with_no_option_drops_the_indices() {
    assert_eq!(selected_after("[(A) (B) (C)]", "Other"), None);
}
