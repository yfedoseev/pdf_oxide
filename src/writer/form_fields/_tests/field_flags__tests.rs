use super::*;

#[test]
fn test_field_flags_bits() {
    assert_eq!(FieldFlags::READ_ONLY.bits(), 1);
    assert_eq!(FieldFlags::REQUIRED.bits(), 2);
    assert_eq!(FieldFlags::NO_EXPORT.bits(), 4);
}

#[test]
fn test_text_field_flags_bits() {
    assert_eq!(TextFieldFlags::MULTILINE.bits(), 1 << 12);
    assert_eq!(TextFieldFlags::PASSWORD.bits(), 1 << 13);
    assert_eq!(TextFieldFlags::COMB.bits(), 1 << 24);
}

#[test]
fn test_button_field_flags_bits() {
    assert_eq!(ButtonFieldFlags::RADIO.bits(), 1 << 15);
    assert_eq!(ButtonFieldFlags::PUSHBUTTON.bits(), 1 << 16);
    assert_eq!(ButtonFieldFlags::NO_TOGGLE_TO_OFF.bits(), 1 << 14);
}

#[test]
fn test_choice_field_flags_bits() {
    assert_eq!(ChoiceFieldFlags::COMBO.bits(), 1 << 17);
    assert_eq!(ChoiceFieldFlags::EDIT.bits(), 1 << 18);
    assert_eq!(ChoiceFieldFlags::MULTI_SELECT.bits(), 1 << 21);
}

#[test]
fn test_combined_flags() {
    let flags = TextFieldFlags::REQUIRED | TextFieldFlags::MULTILINE;
    assert!(flags.contains(TextFieldFlags::REQUIRED));
    assert!(flags.contains(TextFieldFlags::MULTILINE));
    assert!(!flags.contains(TextFieldFlags::PASSWORD));
}

#[test]
fn test_text_alignment_q_value() {
    assert_eq!(TextAlignment::Left.q_value(), 0);
    assert_eq!(TextAlignment::Center.q_value(), 1);
    assert_eq!(TextAlignment::Right.q_value(), 2);
}

#[test]
fn test_default_flags() {
    assert_eq!(FieldFlags::default(), FieldFlags::empty());
    assert_eq!(TextFieldFlags::default(), TextFieldFlags::empty());
    assert_eq!(ButtonFieldFlags::default(), ButtonFieldFlags::empty());
    assert_eq!(ChoiceFieldFlags::default(), ChoiceFieldFlags::empty());
}
