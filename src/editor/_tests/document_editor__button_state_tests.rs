use super::*;

/// A document whose object 3 is a check box widget with on state
/// `Checked` (and a down appearance `Pressed`), and whose object 4 is
/// one with no appearance.
fn editor() -> DocumentEditor {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [] /Count 0 >>",
        "<< /Subtype /Widget /FT /Btn /AP << /N << /Off 5 0 R /Checked 5 0 R >> \
             /D << /Off 5 0 R /Pressed 5 0 R >> >> >>",
        "<< /Subtype /Widget /FT /Btn >>",
        "<< /Length 0 >>\nstream\n\nendstream",
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    pdf.extend_from_slice(b"xref\n0 6\n0000000000 65535 f \n");
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    DocumentEditor::from_bytes(pdf).unwrap()
}

fn dict(editor: &DocumentEditor, id: u32) -> HashMap<String, Object> {
    editor
        .source
        .load_object(ObjectRef::new(id, 0))
        .unwrap()
        .as_dict()
        .unwrap()
        .clone()
}

/// The /DA colour operator is kept as written, the last one winning.
#[test]
fn test_da_colour_operator() {
    assert_eq!(DocumentEditor::da_colour_operator("/Helv 12 Tf 1 0 0 rg"), "1 0 0 rg");
    assert_eq!(DocumentEditor::da_colour_operator("0.5 g /Helv 0 Tf"), "0.5 g");
    assert_eq!(DocumentEditor::da_colour_operator("0 g 0 0 0 1 k /F1 9 Tf"), "0 0 0 1 k");
    assert_eq!(DocumentEditor::da_colour_operator("/Helv 12 Tf"), "");
}

/// §12.7.4.2.3: a check box's on state is its appearance name other
/// than `Off`, from the normal and down appearances.
#[test]
fn test_on_states_are_the_appearance_names_other_than_off() {
    let editor = editor();
    assert_eq!(editor.widget_on_states(&dict(&editor, 3)), ["Checked", "Pressed"]);
    assert!(editor.widget_on_states(&dict(&editor, 4)).is_empty());
}

/// A set check box is written as its own on state, `Yes` only when it
/// has no appearance; a name as given when a widget has it, or when no
/// widget declares its states.
#[test]
fn test_button_values_are_names() {
    use crate::editor::form_fields::FormFieldValue;
    let editor = editor();
    let on = FormFieldValue::Boolean(true);
    assert_eq!(editor.button_state_for(&dict(&editor, 3), &on).unwrap(), "Checked");
    assert_eq!(editor.button_state_for(&dict(&editor, 4), &on).unwrap(), "Yes");
    let off = FormFieldValue::Boolean(false);
    assert_eq!(editor.button_state_for(&dict(&editor, 3), &off).unwrap(), "Off");
    let named = FormFieldValue::Choice("Checked".into());
    assert_eq!(editor.button_state_for(&dict(&editor, 3), &named).unwrap(), "Checked");
    let free = FormFieldValue::Choice("medium".into());
    assert_eq!(editor.button_state_for(&dict(&editor, 4), &free).unwrap(), "medium");
}

/// Table 227: `/Opt` holds each widget's export value, by index, and a
/// value that is neither an on state nor an export value selects nothing.
#[test]
fn test_export_value_selects_the_widget_at_its_index() {
    use crate::editor::form_fields::FormFieldValue;
    let editor = radio_editor();
    let group = dict(&editor, 3);
    let choice = |s: &str| FormFieldValue::Choice(s.to_string());
    assert_eq!(editor.button_state_for(&group, &choice("Right")).unwrap(), "1");
    assert_eq!(editor.button_state_for(&group, &choice("Left")).unwrap(), "0");
    assert_eq!(editor.button_state_for(&group, &choice("1")).unwrap(), "1");
    assert!(editor.button_state_for(&group, &choice("Middle")).is_err());
    assert!(
        editor
            .button_state_for(&group, &FormFieldValue::Boolean(true))
            .is_err(),
        "true does not say which of two on states"
    );
}

/// Table 227 ties `/Opt` to the kids by index: a kid that cannot be read
/// keeps its place, so `Right` still names the second kid.
#[test]
fn test_unreadable_kid_keeps_the_export_value_indices() {
    use crate::editor::form_fields::FormFieldValue;
    let editor = radio_editor();
    let mut group = dict(&editor, 3);
    group.insert(
        "Kids".to_string(),
        Object::Array(vec![
            Object::Reference(ObjectRef::new(99, 0)),
            Object::Reference(ObjectRef::new(5, 0)),
        ]),
    );
    let right = FormFieldValue::Choice("Right".to_string());
    assert_eq!(editor.button_state_for(&group, &right).unwrap(), "1");
    assert!(editor
        .button_state_for(&group, &FormFieldValue::Choice("Left".to_string()))
        .is_err());
}

/// Object 3 is a radio group with kids 4 (on state `0`) and 5 (on state
/// `1`) and `/Opt [(Left) (Right)]`.
fn radio_editor() -> DocumentEditor {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [] /Count 0 >>",
        "<< /FT /Btn /Ff 49152 /T (side) /Kids [4 0 R 5 0 R] /Opt [(Left) (Right)] >>",
        "<< /Subtype /Widget /Parent 3 0 R /AP << /N << /0 6 0 R /Off 6 0 R >> >> >>",
        "<< /Subtype /Widget /Parent 3 0 R /AP << /N << /1 6 0 R /Off 6 0 R >> >> >>",
        "<< /Length 0 >>\nstream\n\nendstream",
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
    DocumentEditor::from_bytes(pdf).unwrap()
}
