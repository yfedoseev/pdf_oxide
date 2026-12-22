use super::*;

/// Text fields `free` (4) and `locked` (5) on page 3, a signed signature
/// field (6, signature 7). `perms` goes in the catalog, `lock` in the
/// signature field.
fn editor(perms: &str, lock: &str) -> DocumentEditor {
    let objects = [
        format!(
            "<< /Type /Catalog /Pages 2 0 R {perms} /AcroForm << /Fields [4 0 R 5 0 R 6 0 R] >> >>"
        ),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Annots [4 0 R 5 0 R 6 0 R] >>"
            .to_string(),
        "<< /Type /Annot /Subtype /Widget /FT /Tx /T (free) /P 3 0 R /Rect [72 700 272 720] >>"
            .to_string(),
        "<< /Type /Annot /Subtype /Widget /FT /Tx /T (locked) /P 3 0 R /Rect [72 650 272 670] >>"
            .to_string(),
        format!(
            "<< /Type /Annot /Subtype /Widget /FT /Sig /T (sig) /P 3 0 R /Rect [0 0 0 0] \
                 /V 7 0 R {lock} >>"
        ),
        "<< /Type /Sig /ByteRange [0 0 0 0] /Contents <00> \
             /Reference [<< /TransformMethod /DocMDP /TransformParams << /P 2 >> >>] >>"
            .to_string(),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    pdf.extend_from_slice(b"xref\n0 8\n0000000000 65535 f \n");
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size 8 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    DocumentEditor::from_bytes(pdf).expect("fixture opens")
}

/// Table 254: P 2 permits filling in fields, not flattening them away.
#[test]
fn test_fill_in_only_certification_refuses_flattening() {
    let mut editor = editor("/Perms << /DocMDP 7 0 R >>", "");
    editor.flatten_forms().expect("staged");
    assert!(editor.check_certification().is_err());
}

/// Table 256: flattening the page of a locked field changes the field.
#[test]
fn test_field_lock_refuses_flattening_its_page() {
    let mut editor = editor("", "/Lock << /Action /Include /Fields [(locked)] >>");
    assert_eq!(editor.field_names_on_source_page(0), ["free", "locked", "sig"]);
    editor.flatten_forms_on_page(0).expect("staged");
    assert!(editor.check_certification().is_err());
}

/// Table 256: a removed locked field is a changed locked field.
#[test]
fn test_field_lock_refuses_removing_the_locked_field() {
    let mut editor = editor("", "/Lock << /Action /Include /Fields [(locked)] >>");
    assert!(editor.remove_form_field("locked").is_err());
    assert!(editor.remove_form_field("free").is_ok());
}

/// §12.8.1: a save of a signed document keeps the signed bytes as an
/// incremental update; one that needs a full rewrite is refused unless
/// the caller opts in.
#[test]
fn test_signed_document_saves_incrementally_or_refuses() {
    use crate::editor::form_fields::FormFieldValue;
    let mut editor = editor("", "");
    assert_eq!(editor.source.signed_signature_count(), 1);
    editor
        .set_form_field_value("free", FormFieldValue::Text("x".into()))
        .expect("fill");
    let full = SaveOptions::full_rewrite();
    assert!(editor
        .save_keeps_signatures(&full)
        .expect("a fill can be appended"));
    editor.set_page_rotation(0, 90).expect("staged");
    let err = editor
        .save_keeps_signatures(&full)
        .expect_err("rotation needs a rewrite");
    assert!(err.to_string().contains("signed signature"), "{err}");
    assert!(editor
        .save_keeps_signatures(&SaveOptions::with_encryption(EncryptionConfig::default()))
        .is_err());
    editor.allow_invalidating_signatures(true);
    assert!(!editor
        .save_keeps_signatures(&full)
        .expect("the caller opted in"));
}

/// An incremental save restores what it derives: the ids it allocated,
/// the objects it staged and the warnings of the previous save.
#[test]
fn test_incremental_save_leaves_the_editor_as_it_was() {
    use crate::editor::form_fields::FormFieldValue;
    let mut editor = editor("", "");
    editor
        .set_form_field_value("free", FormFieldValue::Text("x".into()))
        .expect("fill");
    let (next_id, staged) = (editor.next_object_id, editor.modified_objects.len());
    let first = editor.write_incremental_to_bytes(false).expect("first");
    assert_eq!(editor.next_object_id, next_id);
    assert_eq!(editor.modified_objects.len(), staged);
    let second = editor.write_incremental_to_bytes(false).expect("second");
    assert!(first == second, "two saves of one fill differ");
}
