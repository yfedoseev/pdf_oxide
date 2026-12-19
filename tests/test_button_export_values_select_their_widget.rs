//! A radio button or check box set by its `/Opt` export value selects the
//! widget at that value's index (ISO 32000-1 §12.7.4.2.3, Table 227), and a
//! value that would select no widget is refused.

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::editor::form_fields::FormFieldValue;
use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::object::{Object, ObjectRef};
use pdf_oxide::PdfDocument;

/// Radio group `side` (object 5) with kids 6 (`/0`) and 7 (`/1`) and
/// `/Opt [(Left) (Right)]`; check box `consent` (object 8, on state `/0`,
/// `/Opt [(Agreed)]`).
fn form() -> Vec<u8> {
    let mut buf = b"%PDF-1.7\n".to_vec();
    let mut off = vec![0usize; 10];
    obj(
        &mut buf,
        &mut off,
        1,
        "<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [5 0 R 8 0 R] >> >>",
    );
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Annots [6 0 R 7 0 R 8 0 R] >>",
    );
    stream(&mut buf, &mut off, 4, b"");
    obj(
        &mut buf,
        &mut off,
        5,
        "<< /FT /Btn /Ff 49152 /T (side) /V /Off /Kids [6 0 R 7 0 R] /Opt [(Left) (Right)] >>",
    );
    obj(
        &mut buf,
        &mut off,
        6,
        "<< /Type /Annot /Subtype /Widget /Parent 5 0 R /P 3 0 R /Rect [100 700 120 720] \
         /AS /Off /AP << /N << /0 9 0 R /Off 9 0 R >> >> >>",
    );
    obj(
        &mut buf,
        &mut off,
        7,
        "<< /Type /Annot /Subtype /Widget /Parent 5 0 R /P 3 0 R /Rect [140 700 160 720] \
         /AS /Off /AP << /N << /1 9 0 R /Off 9 0 R >> >> >>",
    );
    obj(
        &mut buf,
        &mut off,
        8,
        "<< /Type /Annot /Subtype /Widget /FT /Btn /T (consent) /V /Off /AS /Off \
         /P 3 0 R /Rect [100 600 120 620] /Opt [(Agreed)] \
         /AP << /N << /0 9 0 R /Off 9 0 R >> >> >>",
    );
    stream(&mut buf, &mut off, 9, b"");
    write_xref(&mut buf, &off);
    buf
}

fn dict(doc: &PdfDocument, id: u32) -> std::collections::HashMap<String, Object> {
    doc.load_object(ObjectRef::new(id, 0))
        .expect("object")
        .as_dict()
        .cloned()
        .expect("a dictionary")
}

fn name(d: &std::collections::HashMap<String, Object>, key: &str) -> Option<String> {
    d.get(key).and_then(|v| v.as_name()).map(str::to_string)
}

fn set_and_reopen(field: &str, value: FormFieldValue) -> PdfDocument {
    let mut editor = DocumentEditor::from_bytes(form()).expect("open");
    editor.set_form_field_value(field, value).expect("set");
    PdfDocument::from_bytes(editor.save_to_bytes().expect("save")).expect("reopen")
}

#[test]
fn test_radio_export_value_selects_the_kid_at_its_index() {
    let doc = set_and_reopen("side", FormFieldValue::Choice("Right".into()));
    assert_eq!(
        name(&dict(&doc, 5), "V").as_deref(),
        Some("1"),
        "/V is the second kid's on state"
    );
    assert_eq!(name(&dict(&doc, 6), "AS").as_deref(), Some("Off"));
    assert_eq!(name(&dict(&doc, 7), "AS").as_deref(), Some("1"));
}

#[test]
fn test_check_box_export_value_turns_it_on() {
    let doc = set_and_reopen("consent", FormFieldValue::Choice("Agreed".into()));
    let check = dict(&doc, 8);
    assert_eq!(name(&check, "V").as_deref(), Some("0"));
    assert_eq!(name(&check, "AS").as_deref(), Some("0"));
}

#[test]
fn test_on_state_name_still_selects_its_kid() {
    let doc = set_and_reopen("side", FormFieldValue::Choice("1".into()));
    assert_eq!(name(&dict(&doc, 5), "V").as_deref(), Some("1"));
    assert_eq!(name(&dict(&doc, 7), "AS").as_deref(), Some("1"));
}

#[test]
fn test_value_no_widget_has_is_refused() {
    let mut editor = DocumentEditor::from_bytes(form()).expect("open");
    assert!(editor
        .set_form_field_value("side", FormFieldValue::Choice("Middle".into()))
        .is_err());
}

#[test]
fn test_true_on_radio_group_with_several_on_states_is_refused() {
    let mut editor = DocumentEditor::from_bytes(form()).expect("open");
    assert!(editor
        .set_form_field_value("side", FormFieldValue::Boolean(true))
        .is_err());
}
