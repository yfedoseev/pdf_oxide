//! The writer measures Base-14 text with the fonts' own metrics.
//!
//! `FontManager` carried a hand-written width table for the Standard-14 faces:
//! every digit 556 in every face (Times' digits are 500), `'` 222 (the right
//! single quote's width; the straight quote at code 39 is 191 in Helvetica and
//! 180 in Times) and `@` 800 everywhere (Helvetica's is 1015, Times' 921). The
//! extraction side reads these fonts with the Adobe Core-14 AFM metrics, so
//! text the writer laid out was measured one way when written and another way
//! when read back — wrapped, centred and right-aligned by widths the font does
//! not have. ISO 32000-1:2008 §9.6.2.2 makes those metrics part of the font.
//!
//! Expected values are the Adobe Core-14 AFM widths (1000-unit em).

use pdf_oxide::writer::FontManager;

fn width(font: &str, ch: char) -> f32 {
    // At 1000 pt the width in points is the AFM width in em units.
    FontManager::new().char_width(ch, font, 1000.0)
}

#[test]
fn test_times_digits_are_half_an_em() {
    for font in [
        "Times-Roman",
        "Times-Bold",
        "Times-Italic",
        "Times-BoldItalic",
    ] {
        for d in '0'..='9' {
            assert_eq!(width(font, d), 500.0, "{font} {d:?}");
        }
    }
}

#[test]
fn test_quotesingle_and_at_are_the_afm_widths() {
    assert_eq!(width("Helvetica", '\''), 191.0);
    assert_eq!(width("Times-Roman", '\''), 180.0);
    assert_eq!(width("Helvetica", '@'), 1015.0);
    assert_eq!(width("Times-Roman", '@'), 921.0);
    assert_eq!(width("Helvetica", '"'), 355.0);
    assert_eq!(width("Times-Roman", '"'), 408.0);
}
