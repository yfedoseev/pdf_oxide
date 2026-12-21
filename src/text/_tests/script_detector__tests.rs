use super::*;

// Script detection tests
#[test]
fn test_detect_han_main_range() {
    assert_eq!(detect_cjk_script(0x4E00), Some(CJKScript::Han));
    assert_eq!(detect_cjk_script(0x6587), Some(CJKScript::Han));
    assert_eq!(detect_cjk_script(0x9FFF), Some(CJKScript::Han));
}

#[test]
fn test_detect_han_extension_a() {
    assert_eq!(detect_cjk_script(0x3400), Some(CJKScript::HanExtensionA));
    assert_eq!(detect_cjk_script(0x4DBF), Some(CJKScript::HanExtensionA));
}

#[test]
fn test_detect_hiragana() {
    assert_eq!(detect_cjk_script(0x3042), Some(CJKScript::Hiragana)); // あ
    assert_eq!(detect_cjk_script(0x3093), Some(CJKScript::Hiragana)); // ん
}

#[test]
fn test_detect_katakana() {
    assert_eq!(detect_cjk_script(0x30A2), Some(CJKScript::Katakana)); // ア
    assert_eq!(detect_cjk_script(0x30F3), Some(CJKScript::Katakana)); // ン
}

#[test]
fn test_detect_hangul() {
    assert_eq!(detect_cjk_script(0xAC00), Some(CJKScript::Hangul)); // 가
    assert_eq!(detect_cjk_script(0xD7AF), Some(CJKScript::Hangul)); // 힣
}

#[test]
fn test_detect_non_cjk() {
    assert_eq!(detect_cjk_script(0x0041), None); // A
    assert_eq!(detect_cjk_script(0x0020), None); // Space
}

// Language inference tests
#[test]
fn test_infer_japanese_with_hiragana() {
    let scripts = vec![(CJKScript::Han, 100), (CJKScript::Hiragana, 50)];
    assert_eq!(infer_document_language(&scripts), Some(DocumentLanguage::Japanese));
}

#[test]
fn test_infer_japanese_with_katakana() {
    let scripts = vec![(CJKScript::Han, 100), (CJKScript::Katakana, 30)];
    assert_eq!(infer_document_language(&scripts), Some(DocumentLanguage::Japanese));
}

#[test]
fn test_infer_korean() {
    let scripts = vec![(CJKScript::Hangul, 100), (CJKScript::Han, 20)];
    assert_eq!(infer_document_language(&scripts), Some(DocumentLanguage::Korean));
}

#[test]
fn test_infer_chinese() {
    let scripts = vec![(CJKScript::Han, 100)];
    assert_eq!(infer_document_language(&scripts), Some(DocumentLanguage::Chinese));
}

// Script transition tests
#[test]
fn test_japanese_han_hiragana_no_split() {
    let result = should_split_on_script_transition(
        Some(CJKScript::Han),
        Some(CJKScript::Hiragana),
        Some(DocumentLanguage::Japanese),
    );
    assert_eq!(result, Some(false));
}

#[test]
fn test_japanese_hiragana_katakana_no_split() {
    let result = should_split_on_script_transition(
        Some(CJKScript::Hiragana),
        Some(CJKScript::Katakana),
        Some(DocumentLanguage::Japanese),
    );
    assert_eq!(result, Some(false));
}

#[test]
fn test_korean_hangul_han_no_split() {
    let result = should_split_on_script_transition(
        Some(CJKScript::Hangul),
        Some(CJKScript::Han),
        Some(DocumentLanguage::Korean),
    );
    assert_eq!(result, Some(false));
}

#[test]
fn test_cjk_to_latin_split() {
    let result = should_split_on_script_transition(
        Some(CJKScript::Han),
        None,
        Some(DocumentLanguage::Chinese),
    );
    assert_eq!(result, Some(true));
}

// Japanese modifier tests
#[test]
fn test_small_hiragana_detection() {
    assert!(is_small_hiragana(0x3041)); // ぁ
    assert!(is_small_hiragana(0x3063)); // っ
    assert!(is_small_hiragana(0x3083)); // ゃ
    assert!(!is_small_hiragana(0x3042)); // あ (normal)
}

#[test]
fn test_small_katakana_detection() {
    assert!(is_small_katakana(0x30A1)); // ァ
    assert!(is_small_katakana(0x30C3)); // ッ
    assert!(is_small_katakana(0x30E3)); // ャ
    assert!(!is_small_katakana(0x30A2)); // ア (normal)
}

#[test]
fn test_combining_marks() {
    assert!(is_combining_mark(0x3099)); // Dakuten
    assert!(is_combining_mark(0x309A)); // Handakuten
    assert!(is_combining_mark(0xFF9E)); // Halfwidth dakuten
}

#[test]
fn test_japanese_modifier() {
    assert!(is_japanese_modifier(0x3063)); // Small tsu
    assert!(is_japanese_modifier(0x30C3)); // Small katakana tsu
    assert!(is_japanese_modifier(0x3099)); // Dakuten
}
