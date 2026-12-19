//! The writer measures a character above ASCII by the Standard 14 AFM width
//! of the WinAnsi byte it writes for it, as the extractor measures that byte
//! on reading the page back.
//!
//! A base-14 font is written with `/Encoding /WinAnsiEncoding`, and each
//! character goes into the show string as its WinAnsi byte (Annex D.2): `é`
//! as 0xE9, `©` as 0xA9, `–` as 0x96. The layout width table
//! covered printable ASCII only, so every one of those measured 500, where
//! Helvetica's `é` is 556 and Times-Roman's `©` is 760. Wrapped, centred and
//! right-aligned text then sat where the reader does not measure it.

use pdf_oxide::writer::FontManager;

#[test]
fn test_writer_widths_above_ascii_are_the_afm_widths() {
    let fm = FontManager::new();
    let cases = [
        ('é', "Helvetica", 556.0),          // eacute, 0xE9
        ('ü', "Helvetica-Bold", 611.0),     // udieresis, 0xFC
        ('©', "Times-Roman", 760.0),        // copyright, 0xA9
        ('ß', "Times-Italic", 500.0),       // germandbls, 0xDF
        ('–', "Times-Roman", 500.0),        // endash, 0x96
        ('—', "Helvetica", 1000.0),         // emdash, 0x97
        ('\u{2019}', "Times-Roman", 333.0), // quoteright, 0x92
        ('\u{a0}', "Helvetica", 278.0),     // no-break space, 0xA0
    ];
    for (ch, font, afm) in cases {
        let w = fm.char_width(ch, font, 1000.0);
        assert!((w - afm).abs() < 0.01, "{ch:?} in {font} measured {w}, the AFM width is {afm}");
    }
}
