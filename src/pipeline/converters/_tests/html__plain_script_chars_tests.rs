use super::plain_script_chars;

/// A digit written as a subscript character goes into `<sub>` plain.
#[test]
fn test_a_script_digit_in_script_markup_is_written_plain() {
    assert_eq!(plain_script_chars("\u{2081}\u{2082}"), "12");
    assert_eq!(plain_script_chars("\u{00B2}"), "2");
    assert_eq!(plain_script_chars("i\u{208B}1"), "i-1");
    assert_eq!(plain_script_chars("\u{2099}\u{209C}"), "nt");
    assert_eq!(plain_script_chars("max"), "max");
}
