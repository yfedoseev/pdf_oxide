use super::*;

#[test]
fn test_a_glyph_name_reads_back_to_its_built_in_code() {
    assert_eq!(code_for_glyph_name("a109"), Some(0xAB));
    assert_eq!(code_for_glyph_name("a112"), Some(0xA8));
    assert_eq!(code_for_glyph_name("a20"), Some(0x34));
    assert_eq!(code_for_glyph_name("alpha"), None);
    for &(code, name, _) in ZAPF_DINGBATS {
        assert_eq!(code_for_glyph_name(name), Some(code), "{name}");
    }
}

#[test]
fn test_table_is_sorted_by_code_with_no_duplicate_code_or_name() {
    for w in ZAPF_DINGBATS.windows(2) {
        assert!(w[0].0 < w[1].0, "{:?} before {:?}", w[0], w[1]);
    }
    let mut names: Vec<&str> = ZAPF_DINGBATS.iter().map(|r| r.1).collect();
    names.sort_unstable();
    names.dedup();
    assert_eq!(names.len(), ZAPF_DINGBATS.len());
}

#[test]
fn test_annex_d6_spot_checks() {
    // ♠ a109 253, ① a120 254, ➾ a191 376, ✁ a1 041, ● a71 154.
    assert_eq!(unicode_for_code(0o253), Some('♠'));
    assert_eq!(unicode_for_code(0o254), Some('①'));
    assert_eq!(unicode_for_code(0o376), Some('➾'));
    assert_eq!(unicode_for_code(0o41), Some('✁'));
    assert_eq!(unicode_for_code(0o154), Some('●'));
    assert_eq!(unicode_for_code(0o360), None, "octal 360 is unencoded");
    assert_eq!(unicode_for_glyph_name("a109"), Some('♠'));
    assert_eq!(unicode_for_glyph_name("a112"), Some('♣'));
    assert_eq!(unicode_for_glyph_name("space"), Some(' '));
    assert_eq!(unicode_for_glyph_name("alpha"), None);
}
