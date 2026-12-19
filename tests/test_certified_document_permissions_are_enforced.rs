//! Edits a certified document's permissions forbid are refused, not saved
//! silently.
//!
//! ISO 32000-1:2008 §12.8.2.2, Table 254: a certification signature's DocMDP
//! transform has `/P` 1 (no changes permitted), 2 (filling forms, signing)
//! or 3 (also annotations). §12.8.2.4, Table 256: a FieldMDP transform locks
//! the fields its `/Action` and `/Fields` name. The editor saved any change
//! to any certified document, and filled locked fields, without a word.

use pdf_oxide::editor::form_fields::FormFieldValue;
use pdf_oxide::editor::DocumentEditor;

/// A form with fields `free` and `locked`. With `docmdp`, the catalog's
/// `/Perms /DocMDP` names a certification signature with that `/P`; with
/// `lock`, the signature field carries a FieldMDP lock on `locked`.
fn file(docmdp: Option<u8>, lock: bool) -> Vec<u8> {
    let perms = docmdp.map_or(String::new(), |_| "/Perms << /DocMDP 7 0 R >>".to_string());
    let reference = match (docmdp, lock) {
        (Some(p), _) => format!(
            "/Reference [<< /Type /SigRef /TransformMethod /DocMDP \
             /TransformParams << /Type /TransformParams /P {p} /V /1.2 >> >>]"
        ),
        (None, true) => "/Reference [<< /Type /SigRef /TransformMethod /FieldMDP \
             /TransformParams << /Type /TransformParams /Action /Include /Fields [(locked)] \
             /V /1.2 >> >>]"
            .to_string(),
        (None, false) => String::new(),
    };
    let lock_entry = if lock {
        "/Lock << /Type /SigFieldLock /Action /Include /Fields [(locked)] >>"
    } else {
        ""
    };
    let objects = [
        format!(
            "<< /Type /Catalog /Pages 2 0 R {perms} /AcroForm << /Fields [4 0 R 5 0 R 6 0 R] \
             /SigFlags 3 >> >>"
        ),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Annots [4 0 R 5 0 R 6 0 R] >>"
            .to_string(),
        "<< /Type /Annot /Subtype /Widget /FT /Tx /T (free) /P 3 0 R /Rect [72 700 272 720] \
         /DA (/Helv 10 Tf 0 g) /V () >>"
            .to_string(),
        "<< /Type /Annot /Subtype /Widget /FT /Tx /T (locked) /P 3 0 R /Rect [72 650 272 670] \
         /DA (/Helv 10 Tf 0 g) /V () >>"
            .to_string(),
        format!(
            "<< /Type /Annot /Subtype /Widget /FT /Sig /T (signature) /P 3 0 R \
             /Rect [0 0 0 0] /V 7 0 R {lock_entry} >>"
        ),
        format!(
            "<< /Type /Sig /Filter /Adobe.PPKLite /SubFilter /adbe.pkcs7.detached \
             /ByteRange [0 0 0 0] /Contents <00> {reference} >>"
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

fn fill(pdf: Vec<u8>, field: &str) -> Result<Vec<u8>, String> {
    let mut editor = DocumentEditor::from_bytes(pdf).map_err(|e| e.to_string())?;
    editor
        .set_form_field_value(field, FormFieldValue::Text("Filled".into()))
        .map_err(|e| e.to_string())?;
    editor.save_to_bytes().map_err(|e| e.to_string())
}

#[test]
fn test_no_changes_certification_refuses_a_form_fill() {
    let err = fill(file(Some(1), false), "free").expect_err("P 1 permits no change");
    assert!(err.contains("DocMDP"), "the error names the permission: {err}");
}

#[test]
fn test_form_fill_certification_allows_a_form_fill() {
    assert!(fill(file(Some(2), false), "free").is_ok());
}

#[test]
fn test_field_lock_refuses_the_locked_field() {
    let err = fill(file(None, true), "locked").expect_err("the field is locked");
    assert!(err.contains("FieldMDP") || err.contains("locked"), "{err}");
}

#[test]
fn test_field_lock_allows_other_fields() {
    assert!(fill(file(None, true), "free").is_ok());
}

#[test]
fn test_uncertified_document_is_edited_freely() {
    // The control.
    assert!(fill(file(None, false), "free").is_ok());
}
