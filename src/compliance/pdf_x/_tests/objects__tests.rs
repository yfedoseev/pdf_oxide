use super::*;

#[test]
fn test_a_subset_font_name_has_a_six_letter_tag() {
    assert!(is_subset("ABCDEF+Body"));
    assert!(!is_subset("Body"));
    assert!(!is_subset("abcdef+Body"));
}

#[test]
fn test_glyph_name_prefers_differences_over_the_base_encoding() {
    let mut d = Dict::new();
    d.insert("BaseEncoding".into(), Object::Name("WinAnsiEncoding".into()));
    d.insert(
        "Differences".into(),
        Object::Array(vec![Object::Integer(65), Object::Name("alpha".into())]),
    );
    let enc = Object::Dictionary(d);
    assert_eq!(glyph_name(Some(&enc), None, 65).as_deref(), Some("alpha"));
    assert_eq!(glyph_name(Some(&enc), None, 66).as_deref(), Some("B"));
    assert_eq!(glyph_name(None, None, 66), None, "no program: its encoding is unknown");
}
