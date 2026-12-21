use super::*;

#[test]
fn test_table_is_sorted_by_code_with_no_duplicate_code_or_name() {
    for w in SYMBOL_NAMES.windows(2) {
        assert!(w[0].0 < w[1].0, "{:?} before {:?}", w[0], w[1]);
    }
    let mut names: Vec<&str> = SYMBOL_NAMES.iter().map(|r| r.1).collect();
    names.sort_unstable();
    names.dedup();
    assert_eq!(names.len(), SYMBOL_NAMES.len());
}

#[test]
fn test_names_the_glyph_list_maps_elsewhere_read_back_to_their_codes() {
    assert_eq!(code_for_glyph_name("alpha"), Some(0x61));
    assert_eq!(code_for_glyph_name("Delta"), Some(0x44));
    assert_eq!(code_for_glyph_name("Omega"), Some(0x57));
    assert_eq!(code_for_glyph_name("mu"), Some(0x6D));
    assert_eq!(code_for_glyph_name("registerserif"), Some(0xD2));
    assert_eq!(code_for_glyph_name("registersans"), Some(0xE2));
    assert_eq!(code_for_glyph_name("a109"), None);
    assert!(has_code(0x57) && !has_code(0x00) && !has_code(0x7F));
}
