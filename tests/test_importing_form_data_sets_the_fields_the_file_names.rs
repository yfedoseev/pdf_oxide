//! FDF and XFDF files fill the fields they name; names the form lacks are reported.

use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::fdf::{read_fdf, FdfField, FdfValue, FdfWriter, XfdfWriter};

/// A one-page form with two text fields.
fn form_pdf() -> Vec<u8> {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [4 0 R 5 0 R] /DA (/Helv 0 Tf 0 g) >> >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Annots [4 0 R 5 0 R] >>",
        "<< /Type /Annot /Subtype /Widget /FT /Tx /T (given) /Rect [10 150 190 170] /F 4 >>",
        "<< /Type /Annot /Subtype /Widget /FT /Tx /T (family) /Rect [10 100 190 120] /F 4 >>",
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    pdf.extend_from_slice(
        format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1).as_bytes(),
    );
    for offset in &offsets {
        pdf.extend_from_slice(format!("{offset:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            objects.len() + 1
        )
        .as_bytes(),
    );
    pdf
}

fn value_of(editor: &mut DocumentEditor, name: &str) -> Option<String> {
    let exported = read_fdf(&editor.export_form_data_fdf_bytes().unwrap()).unwrap();
    exported
        .into_iter()
        .find(|e| e.name == name)
        .and_then(|e| match e.value {
            FdfValue::Text(text) => Some(text),
            _ => None,
        })
}

#[test]
fn test_an_fdf_fills_the_fields_it_names_and_reports_the_rest() {
    let mut fdf = FdfWriter::new();
    fdf.add_field(FdfField::new("given", FdfValue::Text("Ada".into())));
    fdf.add_field(FdfField::new("family", FdfValue::Text("Lovelace".into())));
    fdf.add_field(FdfField::new("nickname", FdfValue::Text("unused".into())));
    let mut editor = DocumentEditor::from_bytes(form_pdf()).unwrap();
    let report = editor
        .import_form_data_fdf_bytes(&fdf.to_bytes().unwrap())
        .unwrap();
    assert_eq!(report.applied, 2);
    assert_eq!(report.unmatched, vec!["nickname".to_string()]);
    assert_eq!(value_of(&mut editor, "given").as_deref(), Some("Ada"));
    assert_eq!(value_of(&mut editor, "family").as_deref(), Some("Lovelace"));
}

#[test]
fn test_an_xfdf_fills_the_fields_it_names() {
    let mut xfdf = XfdfWriter::new();
    xfdf.add_field("given", "Grace & <Hopper>");
    let mut editor = DocumentEditor::from_bytes(form_pdf()).unwrap();
    let report = editor
        .import_form_data_xfdf_bytes(&xfdf.to_bytes())
        .unwrap();
    assert_eq!(report.applied, 1);
    assert!(report.unmatched.is_empty());
    assert_eq!(value_of(&mut editor, "given").as_deref(), Some("Grace & <Hopper>"));
}

#[test]
fn test_imported_values_survive_a_save_and_reopen() {
    let mut fdf = FdfWriter::new();
    fdf.add_field(FdfField::new("given", FdfValue::Text("Ada".into())));
    let mut editor = DocumentEditor::from_bytes(form_pdf()).unwrap();
    editor
        .import_form_data_fdf_bytes(&fdf.to_bytes().unwrap())
        .unwrap();
    let saved = editor.save_to_bytes().unwrap();
    let mut reopened = DocumentEditor::from_bytes(saved).unwrap();
    assert_eq!(value_of(&mut reopened, "given").as_deref(), Some("Ada"));
}

#[test]
fn test_a_file_that_is_not_form_data_is_an_error_and_changes_nothing() {
    let mut fdf = FdfWriter::new();
    fdf.add_field(FdfField::new("given", FdfValue::Text("Ada".into())));
    let mut editor = DocumentEditor::from_bytes(form_pdf()).unwrap();
    editor
        .import_form_data_fdf_bytes(&fdf.to_bytes().unwrap())
        .unwrap();
    assert!(editor.import_form_data_fdf_bytes(b"not an fdf").is_err());
    assert!(editor.import_form_data_xfdf_bytes(b"not xml").is_err());
    assert_eq!(value_of(&mut editor, "given").as_deref(), Some("Ada"));
}

#[test]
fn test_an_fdf_with_indirect_field_objects_fills_the_form() {
    let fdf = b"%FDF-1.2\n1 0 obj\n<< /FDF << /Fields [2 0 R] >> >>\nendobj\n2 0 obj\n<< /T (family) /V (Hopper) >>\nendobj\n";
    let mut editor = DocumentEditor::from_bytes(form_pdf()).unwrap();
    let report = editor.import_form_data_fdf_bytes(fdf).unwrap();
    assert_eq!(report.applied, 1);
    assert_eq!(value_of(&mut editor, "family").as_deref(), Some("Hopper"));
}

#[test]
fn test_an_xfdf_value_in_cdata_fills_the_field_with_that_text() {
    let xfdf = br#"<xfdf><fields><field name="given"><value><![CDATA[A & B]]></value></field></fields></xfdf>"#;
    let mut editor = DocumentEditor::from_bytes(form_pdf()).unwrap();
    editor.import_form_data_xfdf_bytes(xfdf).unwrap();
    assert_eq!(value_of(&mut editor, "given").as_deref(), Some("A & B"));
}

#[test]
fn test_a_file_naming_a_field_twice_keeps_the_last_value() {
    let mut fdf = FdfWriter::new();
    fdf.add_field(FdfField::new("given", FdfValue::Text("first".into())));
    fdf.add_field(FdfField::new("given", FdfValue::Text("second".into())));
    let mut editor = DocumentEditor::from_bytes(form_pdf()).unwrap();
    let report = editor
        .import_form_data_fdf_bytes(&fdf.to_bytes().unwrap())
        .unwrap();
    assert_eq!(report.applied, 2);
    assert_eq!(value_of(&mut editor, "given").as_deref(), Some("second"));
}
