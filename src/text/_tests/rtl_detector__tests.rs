#[test]
fn test_run_order_follows_the_letters_of_the_runs() {
    assert_eq!(run_order(["hello", "world"]), RunOrder::LeftToRight);
    assert_eq!(run_order(["(2024)", "12"]), RunOrder::LeftToRight);
    assert_eq!(run_order(["שלום", "עולם"]), RunOrder::RightToLeft);
    // A number takes the direction of the Hebrew around it.
    assert_eq!(run_order(["שלום", "(2024)"]), RunOrder::RightToLeft);
    assert_eq!(run_order(["مرحبا"]), RunOrder::RightToLeft);
    assert_eq!(run_order(["שלום", "PDF"]), RunOrder::AsDrawn);
}
use super::*;

#[test]
fn test_basic_script_detection() {
    assert_eq!(detect_rtl_script(0x0627), Some(RTLScript::Arabic)); // ALEF
    assert_eq!(detect_rtl_script(0x05D0), Some(RTLScript::Hebrew)); // ALEF
    assert_eq!(detect_rtl_script(0x0041), None); // Latin 'A'
}

#[test]
fn test_right_joining_arabic() {
    // Joining_Type = R (right-joining only): alef, dal, thal, reh, zain,
    // waw, teh marbuta.
    for r in [
        0x0627, 0x0622, 0x0623, 0x0625, 0x062F, 0x0630, 0x0631, 0x0632, 0x0648, 0x0629,
    ] {
        assert!(is_right_joining_arabic(r), "{r:#06X} should be right-joining");
    }
    // Dual-joining letters (beh, teh, lam, qaf, …) and yeh-hamza are NOT R.
    for d in [0x0628, 0x062A, 0x0644, 0x0642, 0x0639, 0x0626] {
        assert!(!is_right_joining_arabic(d), "{d:#06X} should be dual-joining");
    }
    // Non-Arabic is never right-joining.
    assert!(!is_right_joining_arabic(0x05D0)); // Hebrew alef
    assert!(!is_right_joining_arabic(0x0041)); // Latin 'A'
}

#[test]
fn test_basic_diacritic_detection() {
    assert!(is_arabic_diacritic(0x064E)); // FATHA
    assert!(is_hebrew_diacritic(0x05BC)); // DAGESH
    assert!(!is_arabic_diacritic(0x0627)); // ALEF (letter)
}

#[test]
fn test_basic_letter_detection() {
    assert!(is_arabic_letter(0x0628)); // BEH
    assert!(is_arabic_letter(0x067E)); // PEH (Persian)
    assert!(is_arabic_letter(0x06A9)); // KEHEH (Persian)
    assert!(is_arabic_letter(0x06CC)); // FARSI YEH
    assert!(!is_arabic_letter(0x06F1)); // EXTENDED ARABIC-INDIC DIGIT ONE
    assert!(!is_arabic_letter(0x06D4)); // ARABIC FULL STOP
    assert!(is_hebrew_letter(0x05D1)); // BET
    assert!(!is_arabic_letter(0x064B)); // FATHATAN (diacritic)
}

#[test]
fn test_lam_alef_basic() {
    assert!(is_lam_alef_ligature(0xFEFC));
    assert_eq!(decompose_lam_alef(0xFEFC), Some((0x0644, 0x0627)));
}
