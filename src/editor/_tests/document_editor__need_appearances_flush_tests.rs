use super::*;
use crate::editor::form_fields::FormFieldValue;

/// Fields `first` (4) and `second` (5); the form is object 6.
fn editor() -> DocumentEditor {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R /AcroForm 6 0 R >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Annots [4 0 R 5 0 R] >>",
        "<< /Type /Annot /Subtype /Widget /FT /Tx /T (first) /P 3 0 R \
             /Rect [100 700 300 720] /DA (/Helv 12 Tf 0 g) >>",
        "<< /Type /Annot /Subtype /Widget /FT /Tx /T (second) /P 3 0 R \
             /Rect [100 600 300 620] /DA (/Helv 12 Tf 0 g) >>",
        "<< /Fields [4 0 R 5 0 R] >>",
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    pdf.extend_from_slice(b"xref\n0 7\n0000000000 65535 f \n");
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size 7 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    DocumentEditor::from_bytes(pdf).expect("fixture opens")
}

/// The flag is set on the form as staged: a field removed earlier is not
/// put back into `/Fields`.
#[test]
fn test_need_appearances_is_set_on_the_staged_form() {
    let mut editor = editor();
    editor.remove_form_field("first").expect("remove");
    editor
        .set_form_field_value("second", FormFieldValue::Text("\u{3B1}".into()))
        .expect("fill");
    editor
        .flush_form_fields_to_modified_objects()
        .expect("flush");
    let form = editor
        .current_object(ObjectRef::new(6, 0))
        .and_then(|f| f.as_dict().cloned())
        .expect("the form");
    assert_eq!(form.get("NeedAppearances"), Some(&Object::Boolean(true)));
    let fields = form
        .get("Fields")
        .and_then(Object::as_array)
        .expect("/Fields");
    assert_eq!(fields, &vec![Object::Reference(ObjectRef::new(5, 0))]);
}
