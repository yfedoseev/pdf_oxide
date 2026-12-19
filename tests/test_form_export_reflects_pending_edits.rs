//! Form data export carries the values set in the same editing session.
//!
//! The editor exported fields read from its source document, while a value
//! set with `set_form_field_value` waits in the editor until save: the export
//! still said `Ada` after the field was set to `Grace`, although the export's
//! documentation promises the modified values.

use pdf_oxide::editor::form_fields::FormFieldValue;
use pdf_oxide::editor::DocumentEditor;

/// One page with a text field `name` whose value is `Ada`.
fn form() -> Vec<u8> {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [4 0 R] >> >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Annots [4 0 R] >>",
        "<< /Type /Annot /Subtype /Widget /FT /Tx /T (name) /V (Ada) /Rect [72 700 272 720] /P 3 0 R >>",
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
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

fn contains(haystack: &[u8], needle: &str) -> bool {
    haystack
        .windows(needle.len())
        .any(|w| w == needle.as_bytes())
}

#[test]
fn test_export_carries_a_value_set_before_it() {
    let mut editor = DocumentEditor::from_bytes(form()).unwrap();
    editor
        .set_form_field_value("name", FormFieldValue::Text("Grace".into()))
        .unwrap();
    let fdf = editor.export_form_data_fdf_bytes().unwrap();
    let xfdf = editor.export_form_data_xfdf_bytes().unwrap();
    for (what, bytes) in [("FDF", &fdf), ("XFDF", &xfdf)] {
        assert!(
            contains(bytes, "Grace") && !contains(bytes, "Ada"),
            "{what} does not carry the value set: {}",
            String::from_utf8_lossy(bytes)
        );
    }
}

/// **The control.** With nothing set, the export carries the file's value.
#[test]
fn test_export_without_edits_carries_the_file_value() {
    let mut editor = DocumentEditor::from_bytes(form()).unwrap();
    assert!(contains(&editor.export_form_data_xfdf_bytes().unwrap(), "Ada"));
}
