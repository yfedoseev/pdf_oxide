use super::*;

#[test]
fn test_code_counts_match_annex_d() {
    let count = |f: fn(u8) -> Option<&'static str>| (0..=255u8).filter(|&c| f(c).is_some()).count();
    assert_eq!(count(standard), 149);
    assert_eq!(count(mac_roman), 208);
    assert_eq!(count(win_ansi), 218);
}

/// The codes where the three encodings name different glyphs.
#[test]
fn test_codes_that_differ_between_encodings() {
    assert_eq!(standard(0x27), Some("quoteright"));
    assert_eq!(win_ansi(0x27), Some("quotesingle"));
    assert_eq!(mac_roman(0x27), Some("quotesingle"));
    assert_eq!(standard(0x60), Some("quoteleft"));
    assert_eq!(win_ansi(0x60), Some("grave"));
    assert_eq!(standard(0xD0), Some("emdash"));
    assert_eq!(win_ansi(0xD0), Some("Eth"));
    assert_eq!(mac_roman(0xD0), Some("endash"));
    assert_eq!(win_ansi(0x80), Some("Euro"));
    assert_eq!(win_ansi(0xB7), Some("periodcentered"));
    assert_eq!(win_ansi(0x9F), Some("Ydieresis"));
    assert_eq!(mac_roman(0xDB), Some("currency"));
    assert_eq!(mac_roman(0xD2), Some("quotedblleft"));
    assert_eq!(win_ansi(0xAD), Some("hyphen"));
    assert_eq!(win_ansi(0xA0), Some("space"));
    assert_eq!(mac_roman(0xCA), Some("space"));
    assert_eq!(win_ansi(0x81), None);
}
