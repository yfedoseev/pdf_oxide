use super::*;

#[test]
fn test_the_standard_order_numbers_space_letters_and_accents_where_the_spec_does() {
    assert_eq!(MAC_STANDARD_GLYPH_ORDER[3], "space");
    assert_eq!(MAC_STANDARD_GLYPH_ORDER[36], "A");
    assert_eq!(MAC_STANDARD_GLYPH_ORDER[68], "a");
    assert_eq!(MAC_STANDARD_GLYPH_ORDER[112], "eacute");
    assert_eq!(MAC_STANDARD_GLYPH_ORDER[257], "dcroat");
}
