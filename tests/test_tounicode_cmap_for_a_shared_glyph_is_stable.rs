//! The ToUnicode CMap a written font carries is one entry per code, in order.
//!
//! `EmbeddedFont::generate_tounicode_cmap` built its `bfchar` list from the
//! subsetter's `HashMap` of code point to glyph and sorted it by glyph alone.
//! Two code points drawn with one glyph — a font that maps both to the same
//! outline — kept hash order between them, so the CMap differed per run, and
//! each became a `bfchar` entry for the same code: two answers to what the
//! code means, where ISO 32000-1:2008 §9.10.3 gives a code one Unicode value.
//! The extraction-side twin was fixed the same way earlier in this release.
//! Now the list is sorted by (glyph, code point) and each glyph keeps its
//! lowest code point.
//!
//! The fixture maps OHM SIGN onto OMEGA's glyph through the font's public
//! glyph lookup: the bundled face draws the two with separate outlines.

use pdf_oxide::fonts::bundled::DEJAVU_SANS;
use pdf_oxide::fonts::GlyphRemapper;
use pdf_oxide::writer::EmbeddedFont;

/// The bundled face with U+2126 OHM SIGN mapped onto the glyph of U+03A9
/// GREEK CAPITAL LETTER OMEGA — the canonical pair a font draws with one
/// outline — and that glyph's id.
fn font_with_a_shared_glyph() -> (EmbeddedFont, u16) {
    let mut font =
        EmbeddedFont::from_data(Some("DejaVuSans".into()), DEJAVU_SANS.to_vec()).unwrap();
    let omega = font.glyph_id(0x03A9).expect("the face draws omega");
    font.extend_glyph_lookup([(0x2126u32, omega)].into_iter().collect());
    assert_eq!(font.glyph_id(0x2126), Some(omega));
    (font, omega)
}

fn cmap(text: &str) -> (String, u16) {
    let (mut font, gid) = font_with_a_shared_glyph();
    font.use_string(text);
    (font.generate_tounicode_cmap(&GlyphRemapper::new()), gid)
}

#[test]
fn test_shared_glyph_has_one_bfchar_entry() {
    let (cmap, gid) = cmap("\u{2126}\u{03A9}x");
    let key = format!("<{gid:04X}> ");
    let entries: Vec<&str> = cmap.lines().filter(|l| l.starts_with(&key)).collect();
    assert_eq!(entries, vec![format!("<{gid:04X}> <03A9>").as_str()], "{cmap}");
}

#[test]
fn test_cmap_is_the_same_on_every_run() {
    let text = "\u{2126}\u{03A9}xyz";
    let first = cmap(text).0;
    for _ in 0..16 {
        assert_eq!(cmap(text).0, first);
    }
}
