//! A form a viewer has extended with usage rights (the catalog's `/Perms /UR3`,
//! ISO 32000-1 §12.8.2.3, Table 258) can still be flattened. A usage-rights
//! signature enables viewer features; it does not attest the document, and a
//! full rewrite cannot keep the bytes it covers, so the save removes it and
//! says so, rather than refusing as it refuses for an approval or certification
//! signature. Without a rewrite (an incremental save) it is kept.

use pdf_oxide::editor::{DocumentEditor, FormFieldValue};
use pdf_oxide::PdfDocument;

/// A one-field form whose catalog names a usage-rights signature (object 8).
fn reader_extended_form() -> Vec<u8> {
    form_with("/Perms << /UR3 8 0 R >>", "/AP << /N 6 0 R >>", "/Kids [3 0 R] /Count 1", "")
}

/// [`reader_extended_form`] with its `/Perms` entries `perms`, the widget's
/// `/AP` entry `ap` (empty: none), the page tree's `/Kids` and `/Count`
/// `kids`, and `fields_extra` added to `/Fields`.
fn form_with(perms: &str, ap: &str, kids: &str, fields_extra: &str) -> Vec<u8> {
    let objects: Vec<String> = vec![
        format!(
            "<< /Type /Catalog /Pages 2 0 R {perms} /AcroForm << /Fields [4 0 R {fields_extra}] \
             /DA (/Helv 12 Tf 0 g) /DR << /Font << /Helv 5 0 R >> >> >> >>"
        ),
        format!("<< /Type /Pages {kids} >>"),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 200] /Contents 7 0 R \
         /Resources << /Font << /Helv 5 0 R >> >> /Annots [4 0 R] >>"
            .to_string(),
        format!(
            "<< /FT /Tx /T (name) /Type /Annot /Subtype /Widget /Rect [20 100 200 124] \
             /DA (/Helv 12 Tf 0 g) {ap} >>"
        ),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_string(),
        "STREAM:/Type /XObject /Subtype /Form /BBox [0 0 180 24]|/Tx BMC\nEMC\n".to_string(),
        "STREAM:|q Q\n".to_string(),
        "<< /Type /Sig /Filter /Adobe.PPKLite /SubFilter /adbe.pkcs7.detached \
         /ByteRange [0 100 200 100] /Contents <00> \
         /Reference [<< /Type /SigRef /TransformMethod /UR3 /TransformParams \
         << /Type /TransformParams /V /2.2 /Form [/FillIn] >> >>] >>"
            .to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 200] /Contents 7 0 R >>".to_string(),
        "<< /FT /Sig /T (approval) /V 11 0 R >>".to_string(),
        "<< /Type /Sig /Filter /Adobe.PPKLite /SubFilter /adbe.pkcs7.detached \
         /ByteRange [0 100 200 100] /Contents <00> >>"
            .to_string(),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        if let Some(rest) = o.strip_prefix("STREAM:") {
            let (dict, data) = rest.split_once('|').unwrap();
            pdf.extend_from_slice(
                format!("<< {dict} /Length {} >>\nstream\n{data}\nendstream", data.len())
                    .as_bytes(),
            );
        } else {
            pdf.extend_from_slice(o.as_bytes());
        }
        pdf.extend_from_slice(b"\nendobj\n");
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

#[test]
fn test_a_reader_extended_form_is_flattened_and_its_usage_rights_removed() {
    let mut editor = DocumentEditor::from_bytes(reader_extended_form()).unwrap();
    editor
        .set_form_field_value("name", FormFieldValue::Text("FILLEDVALUE".into()))
        .unwrap();
    editor.flatten_forms().unwrap();
    let saved = editor.save_to_bytes().expect("the flattened form is saved");
    let warnings = editor.flatten_warnings().to_vec();
    assert!(
        warnings.iter().any(|w| w.contains("usage-rights")),
        "the removal is reported: {warnings:?}"
    );
    let doc = PdfDocument::from_bytes(saved).unwrap();
    let catalog = doc.catalog().unwrap();
    let perms = catalog.as_dict().and_then(|c| c.get("Perms")).cloned();
    let names_ur3 = perms
        .and_then(|p| doc.resolve_object(&p).ok())
        .and_then(|p| p.as_dict().map(|d| d.contains_key("UR3")))
        .unwrap_or(false);
    assert!(!names_ur3, "the catalog no longer names the usage-rights signature");
    assert!(doc.extract_text(0).unwrap().contains("FILLEDVALUE"), "the value is baked");
}

/// A save that needs no rewrite (a filled value, no flattening) is written as
/// an incremental update, which keeps the usage rights as they are.
#[test]
fn test_a_fill_without_a_rewrite_keeps_the_usage_rights() {
    let original = reader_extended_form();
    let mut editor = DocumentEditor::from_bytes(original.clone()).unwrap();
    editor
        .set_form_field_value("name", FormFieldValue::Text("FILLEDVALUE".into()))
        .unwrap();
    let saved = editor.save_to_bytes().unwrap();
    assert!(saved.starts_with(&original), "an incremental update keeps the signed bytes");
    assert!(editor
        .flatten_warnings()
        .iter()
        .all(|w| !w.contains("usage-rights")));
}

/// The removal holds whatever else the save changes in the catalog: a filled
/// widget with no appearance (which stages the catalog for /NeedAppearances)
/// and a removed page, saved as a full rewrite.
#[test]
fn test_usage_rights_stay_removed_when_a_fill_and_a_page_removal_are_saved() {
    let pdf = form_with("/Perms << /UR3 8 0 R >>", "", "/Kids [3 0 R 9 0 R] /Count 2", "");
    let mut editor = DocumentEditor::from_bytes(pdf).unwrap();
    editor
        .set_form_field_value("name", FormFieldValue::Text("FILLEDVALUE".into()))
        .unwrap();
    editor.remove_page(1).unwrap();
    let saved = editor.save_to_bytes().expect("the rewrite is saved");
    let doc = PdfDocument::from_bytes(saved).unwrap();
    let catalog = doc.catalog().unwrap();
    let names_ur3 = catalog
        .as_dict()
        .and_then(|c| c.get("Perms"))
        .and_then(|p| doc.resolve_object(p).ok())
        .and_then(|p| p.as_dict().map(|d| d.contains_key("UR3")))
        .unwrap_or(false);
    assert!(!names_ur3, "the catalog no longer names the usage-rights signature");
}

/// An approval signature still refuses the rewrite, also when the usage-rights
/// signature is named twice (/UR and /UR3 the same object).
#[test]
fn test_an_approval_signature_still_refuses_beside_usage_rights_named_twice() {
    let pdf = form_with(
        "/Perms << /UR 8 0 R /UR3 8 0 R >>",
        "/AP << /N 6 0 R >>",
        "/Kids [3 0 R] /Count 1",
        "10 0 R",
    );
    let mut editor = DocumentEditor::from_bytes(pdf).unwrap();
    editor
        .set_form_field_value("name", FormFieldValue::Text("FILLEDVALUE".into()))
        .unwrap();
    editor.flatten_forms().unwrap();
    let err = editor
        .save_to_bytes()
        .expect_err("the approval signature is kept");
    assert!(err.to_string().contains("signed signature"), "{err}");
}

/// The older /UR entry is removed as /UR3 is, and the report names it.
#[test]
fn test_the_older_ur_entry_is_removed_and_named() {
    let pdf =
        form_with("/Perms << /UR 8 0 R >>", "/AP << /N 6 0 R >>", "/Kids [3 0 R] /Count 1", "");
    let mut editor = DocumentEditor::from_bytes(pdf).unwrap();
    editor
        .set_form_field_value("name", FormFieldValue::Text("FILLEDVALUE".into()))
        .unwrap();
    editor.flatten_forms().unwrap();
    editor.save_to_bytes().unwrap();
    let warnings = editor.flatten_warnings().to_vec();
    assert!(
        warnings
            .iter()
            .any(|w| w.contains("/UR)") || w.contains("(/UR)")),
        "{warnings:?}"
    );
}
