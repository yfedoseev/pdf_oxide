//! Setting a check box or a radio group writes the widgets' own on-state
//! names, as names, on every widget.
//!
//! ISO 32000-1:2008 §12.7.4.2.3: a check box's appearance dictionary names
//! its on state (any name; `Yes` is only recommended) beside `Off`; `V` and
//! the widget's `AS` hold that name. §12.7.4.2.4: in a radio group the kid
//! whose on state equals the value has it as its `AS`, every other kid
//! `Off`, and `V` on the parent is a name. Setting a check box wrote `/Yes`
//! whatever the widget's on state was, and setting a radio group wrote text
//! strings, on the parent only, leaving the kids' `AS` as they were.

use pdf_oxide::editor::form_fields::FormFieldValue;
use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::object::{Object, ObjectRef};
use pdf_oxide::PdfDocument;

fn file(fields: &str, annots: &str, objects_from_5: &[String]) -> Vec<u8> {
    let mut objects = vec![
        format!("<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [{fields}] >> >>"),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        format!("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Annots [{annots}] >>"),
        "<< /Length 0 >>\nstream\n\nendstream".to_string(),
    ];
    objects.extend_from_slice(objects_from_5);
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

/// An appearance dictionary with the on state `on` and `Off`, both using the
/// empty stream 4.
fn ap(on: &str) -> String {
    format!("/AP << /N << /{on} 4 0 R /Off 4 0 R >> >>")
}

fn entry(doc: &PdfDocument, id: u32, key: &str) -> Option<Object> {
    let obj = doc.load_object(ObjectRef::new(id, 0)).unwrap();
    obj.as_dict().and_then(|d| d.get(key).cloned())
}

fn name(n: &str) -> Option<Object> {
    Some(Object::Name(n.to_string()))
}

#[test]
fn test_check_box_is_set_to_its_own_on_state() {
    let pdf = file(
        "5 0 R",
        "5 0 R",
        &[format!(
            "<< /Type /Annot /Subtype /Widget /FT /Btn /T (agree) /P 3 0 R \
             /Rect [72 700 90 718] /V /Off /AS /Off {} >>",
            ap("Checked")
        )],
    );
    let mut editor = DocumentEditor::from_bytes(pdf).unwrap();
    editor
        .set_form_field_value("agree", FormFieldValue::Boolean(true))
        .unwrap();
    let doc = PdfDocument::from_bytes(editor.save_to_bytes().unwrap()).unwrap();
    assert_eq!(entry(&doc, 5, "V"), name("Checked"));
    assert_eq!(entry(&doc, 5, "AS"), name("Checked"));
}

#[test]
fn test_check_box_cleared_is_off() {
    let pdf = file(
        "5 0 R",
        "5 0 R",
        &[format!(
            "<< /Type /Annot /Subtype /Widget /FT /Btn /T (agree) /P 3 0 R \
             /Rect [72 700 90 718] /V /Checked /AS /Checked {} >>",
            ap("Checked")
        )],
    );
    let mut editor = DocumentEditor::from_bytes(pdf).unwrap();
    editor
        .set_form_field_value("agree", FormFieldValue::Boolean(false))
        .unwrap();
    let doc = PdfDocument::from_bytes(editor.save_to_bytes().unwrap()).unwrap();
    assert_eq!(entry(&doc, 5, "V"), name("Off"));
    assert_eq!(entry(&doc, 5, "AS"), name("Off"));
}

#[test]
fn test_radio_group_sets_the_chosen_kid_and_clears_the_others() {
    // Radio flag (bit 16) and NoToggleToOff (bit 15): Ff 49152.
    let kid = |on: &str, y: u32| {
        format!(
            "<< /Type /Annot /Subtype /Widget /Parent 5 0 R /P 3 0 R \
             /Rect [72 {y} 90 {}] /AS /Off {} >>",
            y + 18,
            ap(on)
        )
    };
    let pdf = file(
        "5 0 R",
        "6 0 R 7 0 R 8 0 R",
        &[
            "<< /FT /Btn /Ff 49152 /T (size) /V /small /Kids [6 0 R 7 0 R 8 0 R] >>".to_string(),
            kid("small", 700),
            kid("medium", 670),
            kid("large", 640),
        ],
    );
    let mut editor = DocumentEditor::from_bytes(pdf).unwrap();
    editor
        .set_form_field_value("size", FormFieldValue::Choice("medium".into()))
        .unwrap();
    let doc = PdfDocument::from_bytes(editor.save_to_bytes().unwrap()).unwrap();
    assert_eq!(entry(&doc, 5, "V"), name("medium"), "V is a name on the parent");
    assert_eq!(entry(&doc, 6, "AS"), name("Off"));
    assert_eq!(entry(&doc, 7, "AS"), name("medium"));
    assert_eq!(entry(&doc, 8, "AS"), name("Off"));
}
