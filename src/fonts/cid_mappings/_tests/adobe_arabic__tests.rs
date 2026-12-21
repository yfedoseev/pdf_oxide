use super::*;

#[test]
fn arabic_block_identity_mapping() {
    // Alef (ا) — Arabic block
    assert_eq!(lookup(0x0627), Some(0x0627));
    // Be (ب)
    assert_eq!(lookup(0x0628), Some(0x0628));
    // Persian-specific letter Pe (پ)
    assert_eq!(lookup(0x067E), Some(0x067E));
    // Persian Che (چ)
    assert_eq!(lookup(0x0686), Some(0x0686));
    // Persian Zhe (ژ)
    assert_eq!(lookup(0x0698), Some(0x0698));
}

#[test]
fn arabic_presentation_forms_supported() {
    // Arabic Presentation Forms-A
    assert_eq!(lookup(0xFB50), Some(0xFB50));
    // Arabic Presentation Forms-B
    assert_eq!(lookup(0xFE70), Some(0xFE70));
}

#[test]
fn non_arabic_returns_none() {
    // ASCII
    assert_eq!(lookup(0x41), None);
    // Latin-Extended-B (the garbage block)
    assert_eq!(lookup(0x01A4), None);
    // Hebrew (different block, not covered by this CMap)
    assert_eq!(lookup(0x05D0), None);
}
