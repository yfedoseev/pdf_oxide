use super::*;

/// Every code of Annex D.5 and D.6 (and the fourteen ornaments) has an
/// advance, and only those: 189 Symbol glyphs, 202 ZapfDingbats glyphs.
#[test]
fn test_tables_cover_the_built_in_encodings() {
    assert_eq!((0..=255u8).filter(|&c| symbol_width(c).is_some()).count(), 189);
    assert_eq!(
        (0..=255u8)
            .filter(|&c| zapf_dingbats_width(c).is_some())
            .count(),
        202
    );
}

#[test]
fn test_sample_advances() {
    assert_eq!(symbol_width(b' '), Some(250.0));
    assert_eq!(symbol_width(b'a'), Some(631.0)); // alpha
    assert_eq!(symbol_width(b'b'), Some(549.0)); // beta
    assert_eq!(zapf_dingbats_width(b'!'), Some(974.0)); // a1
    assert_eq!(zapf_dingbats_width(b'"'), Some(961.0)); // a2
    assert_eq!(symbol_width(0x7F), None);
}
