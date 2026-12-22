use super::*;

/// A radio's on state is its export value — `/MFJ`, `/1` — and any
/// name but `Off` is a selected state (ISO 32000-1 §12.7.4.2.3).
#[test]
fn test_a_radio_selected_with_a_custom_export_value_is_checked() {
    assert_eq!(checkbox_mark(&FieldValue::Name("MFJ".into())), "☑");
    assert_eq!(checkbox_mark(&FieldValue::Name("1".into())), "☑");
    assert_eq!(checkbox_mark(&FieldValue::Name("Off".into())), "☐");
    assert_eq!(checkbox_mark(&FieldValue::None), "☐");
}
