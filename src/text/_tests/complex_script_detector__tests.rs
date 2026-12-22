#[test]
fn test_a_pre_base_sign_in_visual_order_moves_after_its_consonant() {
    // `ে` drawn at 0, `স` at 6: visual order, read `সে`.
    let visual = [('\u{09C7}', 0.0), ('\u{09B8}', 6.0)];
    assert_eq!(logical_order_of_pre_base_signs(&visual, true), Some(vec![1, 0]));
    // The sign moves past a conjunct: `ি` `স` `্` `ত` reads `স্তি`.
    let conjunct = [
        ('\u{09BF}', 0.0),
        ('\u{09B8}', 5.0),
        ('\u{09CD}', 11.0),
        ('\u{09A4}', 11.0),
    ];
    assert_eq!(logical_order_of_pre_base_signs(&conjunct, true), Some(vec![1, 2, 3, 0]));
    // Logical order already: `ক` (x 6) then its sign drawn left of it
    // (x 0), then `স`: the sign is `ক`'s and stays.
    let logical = [('\u{0995}', 6.0), ('\u{09C7}', 0.0), ('\u{09B8}', 12.0)];
    assert_eq!(logical_order_of_pre_base_signs(&logical, true), None);
    // A sign drawn right of the consonant after it is not out of place.
    let after = [('\u{09BF}', 9.0), ('\u{09B8}', 3.0)];
    assert_eq!(logical_order_of_pre_base_signs(&after, true), None);
    // The same property in Devanagari.
    let deva = [('\u{093F}', 0.0), ('\u{0915}', 4.0)];
    assert_eq!(logical_order_of_pre_base_signs(&deva, true), Some(vec![1, 0]));
    // Without recorded origins positions only rise: a sign that opens a
    // word moves, one after a letter of its script does not.
    let unmeasured = [('\u{0995}', 0.0), ('\u{09C7}', 6.0), ('\u{09B8}', 12.0)];
    // Two signs in a row in visual order, `িশিখ`, read `শিখি`: the second
    // follows a consonant that already took the first.
    let two = [
        ('\u{09BF}', 0.0),
        ('\u{09B6}', 4.0),
        ('\u{09BF}', 10.0),
        ('\u{0996}', 14.0),
    ];
    assert_eq!(logical_order_of_pre_base_signs(&two, false), Some(vec![1, 0, 3, 2]));
    assert_eq!(logical_order_of_pre_base_signs(&unmeasured, false), None);
    assert_eq!(logical_order_of_pre_base_signs(&visual, false), Some(vec![1, 0]));
    // A reordering is kept only when it leaves the syllables well formed.
    assert_eq!(syllable_grammar_breaks(&['\u{09B6}', '\u{09BF}', '\u{0996}', '\u{09BF}']), 0);
    assert_eq!(syllable_grammar_breaks(&['\u{09BF}', '\u{09B6}', '\u{09BF}', '\u{0996}']), 1);
    assert_eq!(syllable_grammar_breaks(&['\u{09BE}', '\u{09C8}', '\u{09A8}']), 1);
    assert_eq!(syllable_grammar_breaks(&['\u{09A8}', '\u{09CD}', '\u{09BE}']), 1);
    // A long run of out-of-place signs is put right in one pass.
    let long: Vec<(char, f32)> = (0..100_000)
        .flat_map(|k| {
            [
                ('\u{09C7}', k as f32 * 10.0),
                ('\u{09B8}', k as f32 * 10.0 + 5.0),
            ]
        })
        .collect();
    let order = logical_order_of_pre_base_signs(&long, true).unwrap();
    assert_eq!(&order[..4], &[1, 0, 3, 2]);
}

use super::*;

// Script detection tests
#[test]
fn test_detect_devanagari_range() {
    assert_eq!(detect_complex_script(0x0915), Some(ComplexScript::Devanagari)); // क (KA)
    assert_eq!(detect_complex_script(0x0928), Some(ComplexScript::Devanagari)); // न (NA)
    assert_eq!(detect_complex_script(0x0971), Some(ComplexScript::Devanagari));
}

#[test]
fn test_detect_thai_range() {
    assert_eq!(detect_complex_script(0x0E01), Some(ComplexScript::Thai)); // ก
    assert_eq!(detect_complex_script(0x0E3F), Some(ComplexScript::Thai));
}

#[test]
fn test_detect_khmer_range() {
    assert_eq!(detect_complex_script(0x1780), Some(ComplexScript::Khmer)); // ក
    assert_eq!(detect_complex_script(0x17FF), Some(ComplexScript::Khmer));
}

#[test]
fn test_detect_tamil_range() {
    assert_eq!(detect_complex_script(0x0B85), Some(ComplexScript::Tamil)); // அ
    assert_eq!(detect_complex_script(0x0BBF), Some(ComplexScript::Tamil));
}

#[test]
fn test_detect_non_complex_script() {
    assert_eq!(detect_complex_script(0x0041), None); // Latin 'A'
    assert_eq!(detect_complex_script(0x0020), None); // Space
}

// Devanagari tests
#[test]
fn test_devanagari_virama_detection() {
    assert!(is_devanagari_virama(0x094D)); // ्
}

#[test]
fn test_devanagari_matra_detection() {
    assert!(is_devanagari_matra(0x093F)); // ि
    assert!(is_devanagari_matra(0x0940)); // ी
    assert!(is_devanagari_matra(0x0947)); // े
    assert!(!is_devanagari_matra(0x0915)); // क (consonant)
}

#[test]
fn test_devanagari_consonant_detection() {
    assert!(is_devanagari_consonant(0x0915)); // क (KA)
    assert!(is_devanagari_consonant(0x0928)); // न (NA)
    assert!(!is_devanagari_consonant(0x0905)); // अ (vowel)
}

// Thai tests
#[test]
fn test_thai_tone_mark_detection() {
    assert!(is_thai_tone_mark(0x0E48)); // ่
    assert!(is_thai_tone_mark(0x0E49)); // ้
    assert!(!is_thai_tone_mark(0x0E01)); // ก (consonant)
}

#[test]
fn test_thai_vowel_modifier_detection() {
    assert!(is_thai_vowel_modifier(0x0E31)); // ั
    assert!(is_thai_vowel_modifier(0x0E34)); // ิ
    assert!(!is_thai_vowel_modifier(0x0E01)); // ก (consonant)
}

#[test]
fn test_thai_digit_detection() {
    assert!(is_thai_digit(0x0E50)); // ๐
    assert!(is_thai_digit(0x0031)); // 1 (Western)
    assert!(!is_thai_digit(0x0E01)); // ก (consonant)
}

// Khmer tests
#[test]
fn test_khmer_coeng_detection() {
    assert!(is_khmer_coeng(0x17D2)); // ្
    assert!(!is_khmer_coeng(0x1780)); // ក (consonant)
}

#[test]
fn test_khmer_vowel_detection() {
    assert!(is_khmer_vowel_inherent(0x17BE)); // ើ
    assert!(is_khmer_vowel_inherent(0x17C6)); // ំ
    assert!(!is_khmer_vowel_inherent(0x1780)); // ក (consonant)
}

// Indic scripts tests
#[test]
fn test_indic_diacritic_detection() {
    // Bengali
    assert!(is_indic_diacritic(0x09CD)); // Virama
                                         // Tamil
    assert!(is_indic_diacritic(0x0BCD)); // Virama
                                         // Telugu
    assert!(is_indic_diacritic(0x0C4D)); // Virama
                                         // Kannada
    assert!(is_indic_diacritic(0x0CCD)); // Virama
                                         // Malayalam
    assert!(is_indic_diacritic(0x0D4D)); // Virama
}
