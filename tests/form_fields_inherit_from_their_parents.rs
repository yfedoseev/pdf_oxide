//! A form field takes the inheritable entries it lacks from its ancestors,
//! and DA and Q from the interactive form dictionary.
//!
//! ISO 32000-1:2008 §12.7.3.1, Table 220: `FT`, `Ff`, `V` and `DV` are
//! inheritable. §12.7.3.3, Table 222: `DA` and `Q` are inheritable, and the
//! AcroForm dictionary's `DA` and `Q` are the document-wide defaults.
//! Table 229: `MaxLen` is inheritable. The form reader read each from the
//! field's own dictionary only, so a kid of a typed parent came out with no
//! type, no flags and no appearance string.

use pdf_oxide::extractors::{FieldType, FieldValue, FormExtractor};
use pdf_oxide::PdfDocument;

fn file(acroform_extra: &str, parent: &str, kid: &str) -> Vec<u8> {
    let objects = [
        format!(
            "<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [5 0 R] {acroform_extra} >> >>"
        ),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Annots [6 0 R] >>".to_string(),
        "<< >>".to_string(),
        format!("<< /T (group) /Kids [6 0 R] {parent} >>"),
        format!(
            "<< /Type /Annot /Subtype /Widget /Parent 5 0 R /P 3 0 R /Rect [72 700 272 720] \
             /T (entry) {kid} >>"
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

fn entry(pdf: Vec<u8>) -> pdf_oxide::extractors::FormField {
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let fields = FormExtractor::extract_fields(&doc).unwrap();
    fields
        .into_iter()
        .find(|f| f.full_name == "group.entry")
        .expect("the terminal field group.entry")
}

#[test]
fn test_kid_inherits_type_flags_value_and_appearance_from_its_parent() {
    let f = entry(file(
        "",
        "/FT /Tx /Ff 1 /V (shared) /DV (default) /DA (/Helv 9 Tf 0 g) /Q 1 /MaxLen 12",
        "",
    ));
    assert_eq!(f.field_type, FieldType::Text);
    assert_eq!(f.flags, Some(1), "ReadOnly is inherited");
    assert_eq!(f.value, FieldValue::Text("shared".into()));
    assert_eq!(f.default_value, Some(FieldValue::Text("default".into())));
    assert_eq!(f.default_appearance.as_deref(), Some("/Helv 9 Tf 0 g"));
    assert_eq!(f.alignment, Some(1));
    assert_eq!(f.max_length, Some(12));
}

#[test]
fn test_kid_entries_override_its_parent() {
    let f = entry(file("", "/FT /Tx /V (shared) /Q 1", "/V (own) /Q 2"));
    assert_eq!(f.value, FieldValue::Text("own".into()));
    assert_eq!(f.alignment, Some(2));
}

#[test]
fn test_da_and_q_fall_back_to_the_acroform_defaults() {
    let f = entry(file("/DA (/Cour 10 Tf 0 g) /Q 2", "/FT /Tx", ""));
    assert_eq!(f.default_appearance.as_deref(), Some("/Cour 10 Tf 0 g"));
    assert_eq!(f.alignment, Some(2));
}
