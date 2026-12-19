//! A combo box's value reads back as a choice, not text.
//!
//! A choice field stores its value as a text string (ISO 32000-1 §12.7.4.4),
//! and the reader converted the stored value by its PDF type alone, so a combo
//! box with `Green` selected read back as `FormFieldValue::Text("Green")`: the
//! `Choice` variant the enum keeps for combo boxes never came back.

use pdf_oxide::editor::{DocumentEditor, FormFieldValue};
use pdf_oxide::geometry::Rect;
use pdf_oxide::writer::form_fields::ComboBoxWidget;

#[test]
fn test_combo_box_value_is_a_choice_after_a_round_trip() {
    let mut editor = DocumentEditor::open("tests/fixtures/simple.pdf").unwrap();
    editor
        .add_form_field(
            0,
            ComboBoxWidget::new("color", Rect::new(100.0, 600.0, 150.0, 20.0))
                .with_options(vec!["Red", "Green", "Blue"])
                .with_value("Green"),
        )
        .unwrap();
    let bytes = editor.save_to_bytes().unwrap();

    let mut reopened = DocumentEditor::from_bytes(bytes).unwrap();
    assert_eq!(
        reopened.get_form_field_value("color").unwrap(),
        Some(FormFieldValue::Choice("Green".to_string()))
    );
}
