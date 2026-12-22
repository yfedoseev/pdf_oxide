use super::*;

#[test]
fn font_bytes_load() {
    assert!(DEJAVU_SANS.len() > 100_000, "DejaVu Sans should be ~760KB");
    assert!(DEJAVU_SANS_BOLD.len() > 100_000);
    // TTF files start with the 'true' or 0x00010000 sfnt version.
    assert_eq!(&DEJAVU_SANS[..4], &[0x00, 0x01, 0x00, 0x00]);
}

#[test]
fn ascii_does_not_need_unicode() {
    assert!(!needs_unicode_font("Hello, World!"));
}

#[test]
fn smart_quote_in_winansi() {
    // U+2019 IS in WinAnsi at 0x92 — no fallback needed.
    assert!(!needs_unicode_font("Pearson\u{2019}s"));
}

#[test]
fn greek_needs_unicode() {
    assert!(needs_unicode_font("β")); // U+03B2
    assert!(needs_unicode_font("σ")); // U+03C3
}

#[test]
fn math_italic_does_not_need_unicode() {
    // Math italic chars get normalized to plain Latin/Greek; the Latin
    // ones land in WinAnsi, the Greek ones DO need the Unicode font.
    assert!(!needs_unicode_font("\u{1D465}")); // 𝑥 → x (Latin → WinAnsi)
    assert!(needs_unicode_font("\u{1D6FD}")); // 𝛽 → β (Greek → needs font)
}
