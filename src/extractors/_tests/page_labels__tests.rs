use super::*;

/// Table 159 sets no upper bound on /St: a start past 32 bits is kept,
/// and the next page's number is one more, not a wrapped one.
#[test]
fn test_start_value_past_32_bits() {
    let range = PageLabelRange::new(0).with_start_value(4_294_967_295);
    assert_eq!(range.format_label(0), "4294967295");
    assert_eq!(range.format_label(1), "4294967296");
    let range = PageLabelRange::new(0).with_start_value(5_000_000_000);
    assert_eq!(range.format_label(0), "5000000000");
}

/// Roman numerals keep one `m` per thousand up to the same cap as the
/// alphabetic styles, so a huge number cannot ask for a label of
/// millions of characters.
#[test]
fn test_roman_thousands_are_capped() {
    assert_eq!(to_roman(3999, false), "mmmcmxcix");
    let huge = to_roman(u64::MAX, true);
    assert!(huge.len() <= MAX_ALPHA_LABEL_REPEATS as usize + 16, "{}", huge.len());
}

#[test]
fn test_to_roman() {
    assert_eq!(to_roman(1, false), "i");
    assert_eq!(to_roman(4, false), "iv");
    assert_eq!(to_roman(9, false), "ix");
    assert_eq!(to_roman(42, false), "xlii");
    assert_eq!(to_roman(100, false), "c");
    assert_eq!(to_roman(1994, false), "mcmxciv");
    assert_eq!(to_roman(1, true), "I");
    assert_eq!(to_roman(4, true), "IV");
}

/// Table 159's alphabetic bands.
///
/// **This test changed sides in an earlier report, and it was asserting the wrong
/// scheme.** It previously required `to_alpha(28) == "AB"`, `52 == "AZ"`
/// and `53 == "BA"` — bijective base-26, the spreadsheet column scheme.
/// Table 159 (`docs/spec/pdf.md`:25614) says "A to Z for the first 26
/// pages, AA to ZZ for the next 26, and so on", which gives each band
/// exactly 26 labels and makes every label in a band a repeated letter.
/// The two schemes agree up to page 27, which is how the old expectations
/// looked plausible.
#[test]
fn test_to_alpha() {
    assert_eq!(to_alpha(1, true), "A");
    assert_eq!(to_alpha(2, true), "B");
    assert_eq!(to_alpha(26, true), "Z");
    assert_eq!(to_alpha(27, true), "AA");
    assert_eq!(to_alpha(28, true), "BB");
    assert_eq!(to_alpha(52, true), "ZZ");
    assert_eq!(to_alpha(53, true), "AAA");
    assert_eq!(to_alpha(1, false), "a");
}

/// A `/St` large enough to ask for a preposterous label is truncated
/// rather than allowed to allocate. The bound is ours, not Table 159's —
/// see `MAX_ALPHA_LABEL_REPEATS`.
#[test]
fn an_absurd_start_value_does_not_allocate_without_bound() {
    let label = to_alpha(u64::from(u32::MAX), true);
    assert_eq!(label.len(), MAX_ALPHA_LABEL_REPEATS as usize);
    assert!(
        label.chars().all(|c| c == label.chars().next().unwrap()),
        "the truncated label is still one repeated letter"
    );
}

#[test]
fn test_format_label() {
    let range = PageLabelRange::new(0)
        .with_style(PageLabelStyle::RomanLower)
        .with_start_value(1);

    assert_eq!(range.format_label(0), "i");
    assert_eq!(range.format_label(1), "ii");
    assert_eq!(range.format_label(2), "iii");
    assert_eq!(range.format_label(3), "iv");
}

#[test]
fn test_format_label_with_prefix() {
    let range = PageLabelRange::new(0)
        .with_style(PageLabelStyle::Decimal)
        .with_prefix("A-")
        .with_start_value(8);

    assert_eq!(range.format_label(0), "A-8");
    assert_eq!(range.format_label(1), "A-9");
    assert_eq!(range.format_label(2), "A-10");
}

#[test]
fn test_get_label() {
    let ranges = vec![
        PageLabelRange::new(0).with_style(PageLabelStyle::RomanLower),
        PageLabelRange::new(4).with_style(PageLabelStyle::Decimal),
        PageLabelRange::new(7)
            .with_style(PageLabelStyle::Decimal)
            .with_prefix("A-")
            .with_start_value(8),
    ];

    // Roman numeral section (pages 0-3)
    assert_eq!(PageLabelExtractor::get_label(&ranges, 0), "i");
    assert_eq!(PageLabelExtractor::get_label(&ranges, 1), "ii");
    assert_eq!(PageLabelExtractor::get_label(&ranges, 3), "iv");

    // Decimal section (pages 4-6)
    assert_eq!(PageLabelExtractor::get_label(&ranges, 4), "1");
    assert_eq!(PageLabelExtractor::get_label(&ranges, 5), "2");
    assert_eq!(PageLabelExtractor::get_label(&ranges, 6), "3");

    // Prefixed section (pages 7+)
    assert_eq!(PageLabelExtractor::get_label(&ranges, 7), "A-8");
    assert_eq!(PageLabelExtractor::get_label(&ranges, 8), "A-9");
}

#[test]
fn test_page_label_style_from_name() {
    assert_eq!(PageLabelStyle::from_name("D"), PageLabelStyle::Decimal);
    assert_eq!(PageLabelStyle::from_name("R"), PageLabelStyle::RomanUpper);
    assert_eq!(PageLabelStyle::from_name("r"), PageLabelStyle::RomanLower);
    assert_eq!(PageLabelStyle::from_name("A"), PageLabelStyle::AlphaUpper);
    assert_eq!(PageLabelStyle::from_name("a"), PageLabelStyle::AlphaLower);
    assert_eq!(PageLabelStyle::from_name("X"), PageLabelStyle::None);
}

#[test]
fn test_page_label_style_to_name() {
    assert_eq!(PageLabelStyle::Decimal.to_name(), Some("D"));
    assert_eq!(PageLabelStyle::RomanUpper.to_name(), Some("R"));
    assert_eq!(PageLabelStyle::RomanLower.to_name(), Some("r"));
    assert_eq!(PageLabelStyle::AlphaUpper.to_name(), Some("A"));
    assert_eq!(PageLabelStyle::AlphaLower.to_name(), Some("a"));
    assert_eq!(PageLabelStyle::None.to_name(), None);
}

#[test]
fn test_page_label_style_roundtrip() {
    for style in [
        PageLabelStyle::Decimal,
        PageLabelStyle::RomanUpper,
        PageLabelStyle::RomanLower,
        PageLabelStyle::AlphaUpper,
        PageLabelStyle::AlphaLower,
    ] {
        let name = style.to_name().unwrap();
        assert_eq!(PageLabelStyle::from_name(name), style);
    }
}

#[test]
fn test_page_label_range_default() {
    let range = PageLabelRange::default();
    assert_eq!(range.start_page, 0);
    assert_eq!(range.style, PageLabelStyle::Decimal);
    assert!(range.prefix.is_none());
    assert_eq!(range.start_value, 1);
}

#[test]
fn test_page_label_range_new() {
    let range = PageLabelRange::new(5);
    assert_eq!(range.start_page, 5);
    assert_eq!(range.style, PageLabelStyle::Decimal);
    assert_eq!(range.start_value, 1);
}

#[test]
fn test_page_label_range_builder() {
    let range = PageLabelRange::new(10)
        .with_style(PageLabelStyle::AlphaUpper)
        .with_prefix("App-")
        .with_start_value(3);
    assert_eq!(range.start_page, 10);
    assert_eq!(range.style, PageLabelStyle::AlphaUpper);
    assert_eq!(range.prefix.as_deref(), Some("App-"));
    assert_eq!(range.start_value, 3);
}

#[test]
fn test_format_label_decimal() {
    let range = PageLabelRange::new(0).with_style(PageLabelStyle::Decimal);
    assert_eq!(range.format_label(0), "1");
    assert_eq!(range.format_label(9), "10");
}

#[test]
fn test_format_label_roman_upper() {
    let range = PageLabelRange::new(0).with_style(PageLabelStyle::RomanUpper);
    assert_eq!(range.format_label(0), "I");
    assert_eq!(range.format_label(3), "IV");
    assert_eq!(range.format_label(8), "IX");
}

#[test]
fn test_format_label_alpha_lower() {
    let range = PageLabelRange::new(0).with_style(PageLabelStyle::AlphaLower);
    assert_eq!(range.format_label(0), "a");
    assert_eq!(range.format_label(1), "b");
    assert_eq!(range.format_label(25), "z");
    assert_eq!(range.format_label(26), "aa");
}

#[test]
fn test_format_label_alpha_upper() {
    let range = PageLabelRange::new(0).with_style(PageLabelStyle::AlphaUpper);
    assert_eq!(range.format_label(0), "A");
    assert_eq!(range.format_label(25), "Z");
    assert_eq!(range.format_label(26), "AA");
}

#[test]
fn test_format_label_none_style() {
    let range = PageLabelRange::new(0).with_style(PageLabelStyle::None);
    assert_eq!(range.format_label(0), "");
    assert_eq!(range.format_label(5), "");
}

#[test]
fn test_format_label_none_style_with_prefix() {
    let range = PageLabelRange::new(0)
        .with_style(PageLabelStyle::None)
        .with_prefix("Cover");
    assert_eq!(range.format_label(0), "Cover");
}

#[test]
fn test_format_label_with_nonzero_start_page() {
    let range = PageLabelRange::new(5)
        .with_style(PageLabelStyle::Decimal)
        .with_start_value(10);
    assert_eq!(range.format_label(5), "10");
    assert_eq!(range.format_label(6), "11");
    assert_eq!(range.format_label(10), "15");
}

#[test]
fn test_get_label_no_ranges() {
    assert_eq!(PageLabelExtractor::get_label(&[], 0), "1");
    assert_eq!(PageLabelExtractor::get_label(&[], 4), "5");
}

#[test]
fn test_get_all_labels() {
    let ranges = vec![
        PageLabelRange::new(0).with_style(PageLabelStyle::RomanLower),
        PageLabelRange::new(3).with_style(PageLabelStyle::Decimal),
    ];
    let labels = PageLabelExtractor::get_all_labels(&ranges, 6);
    assert_eq!(labels, vec!["i", "ii", "iii", "1", "2", "3"]);
}

#[test]
fn test_get_all_labels_empty() {
    let labels = PageLabelExtractor::get_all_labels(&[], 3);
    assert_eq!(labels, vec!["1", "2", "3"]);
}

#[test]
fn test_to_roman_zero() {
    assert_eq!(to_roman(0, false), "");
    assert_eq!(to_roman(0, true), "");
}

#[test]
fn test_to_roman_large_numbers() {
    assert_eq!(to_roman(3999, false), "mmmcmxcix");
    assert_eq!(to_roman(3999, true), "MMMCMXCIX");
}

#[test]
fn test_to_roman_all_subtractive() {
    assert_eq!(to_roman(4, false), "iv");
    assert_eq!(to_roman(9, false), "ix");
    assert_eq!(to_roman(40, false), "xl");
    assert_eq!(to_roman(90, false), "xc");
    assert_eq!(to_roman(400, false), "cd");
    assert_eq!(to_roman(900, false), "cm");
}

#[test]
fn test_to_alpha_zero() {
    assert_eq!(to_alpha(0, true), "");
    assert_eq!(to_alpha(0, false), "");
}

/// The band boundaries a long way out.
///
/// **This test changed sides in an earlier report for the same reason as
/// `test_to_alpha`**: it asserted `to_alpha(702) == "ZZ"`, which is
/// bijective base-26's last two-letter value (26 x 27). Under Table 159 a
/// band is 26 labels wide, so 702 is in the 27th band and its label is
/// twenty-seven `Z`s. `703` opening a new band is common to both schemes,
/// which is why only the first line moved.
#[test]
fn test_to_alpha_multi_digit() {
    assert_eq!(to_alpha(702, true), "Z".repeat(27));
    assert_eq!(to_alpha(703, true), "A".repeat(28));
    // The band arithmetic, stated directly: label n is letter
    // ((n - 1) mod 26) repeated ((n - 1) div 26 + 1) times.
    assert_eq!(to_alpha(26 * 5, true), "Z".repeat(5));
    assert_eq!(to_alpha(26 * 5 + 1, true), "A".repeat(6));
}

#[test]
fn test_page_label_style_eq_and_copy() {
    let s1 = PageLabelStyle::Decimal;
    let s2 = s1; // Copy
    assert_eq!(s1, s2);
}

#[test]
fn test_page_label_range_clone_eq() {
    let r1 = PageLabelRange::new(0).with_prefix("X-");
    let r2 = r1.clone();
    assert_eq!(r1, r2);
}

#[test]
fn test_page_label_style_debug() {
    let debug = format!("{:?}", PageLabelStyle::RomanUpper);
    assert!(debug.contains("RomanUpper"));
}

#[test]
fn test_decode_text_string_utf16be() {
    // UTF-16BE BOM (FE FF) followed by "A" (0x0041)
    let bytes = vec![0xFE, 0xFF, 0x00, 0x41];
    let result = PageLabelExtractor::decode_text_string(&bytes);
    assert_eq!(result, Some("A".to_string()));
}

#[test]
fn test_decode_text_string_pdfdoc() {
    // Simple ASCII in PDFDocEncoding
    let bytes = b"Hello";
    let result = PageLabelExtractor::decode_text_string(bytes);
    assert_eq!(result, Some("Hello".to_string()));
}
