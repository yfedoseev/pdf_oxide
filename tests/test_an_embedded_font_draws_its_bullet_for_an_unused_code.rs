//! A code WinAnsiEncoding leaves unused shows the bullet (ISO 32000-1:2008 Annex D.2, note 3)
//! of an embedded program too, unless the program has a glyph of its own at the code.
#![cfg(feature = "rendering")]

#[path = "common/truetype.rs"]
mod truetype;

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;
use truetype::{font, page, Glyph, Subtable};

/// The width in points of the box drawn for each of the codes in one TrueType font.
fn drawn(subtables: &[Subtable], encoding: &str, codes: &[u8]) -> Vec<usize> {
    drawn_with_flags(32, subtables, encoding, codes)
}

fn drawn_with_flags(
    flags: u32,
    subtables: &[Subtable],
    encoding: &str,
    codes: &[u8],
) -> Vec<usize> {
    let glyphs = [
        Glyph {
            name: ".notdef",
            ink: 0,
        },
        Glyph {
            name: "bullet",
            ink: 300,
        },
        Glyph {
            name: "A",
            ink: 600,
        },
        Glyph {
            name: "section",
            ink: 900,
        },
    ];
    let program = font(&glyphs, subtables);
    let width = |&code: &u8| {
        let doc = PdfDocument::from_bytes(page(&program, flags, encoding, &[code])).unwrap();
        let image = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
        let row = image.width as usize * 90;
        (0..image.width as usize)
            .filter(|x| image.data[(row + x) * 4] < 128)
            .count()
    };
    codes.iter().map(width).collect()
}

const UNUSED: [u8; 6] = [0x7F, 0x81, 0x8D, 0x8F, 0x90, 0x9D];

#[test]
fn test_an_unused_code_draws_the_bullet_of_the_program() {
    let unicode = Subtable {
        platform: 3,
        encoding: 1,
        map: vec![(0x2022, 1), (0x41, 2), (0xA7, 3)],
    };
    let named = "/Encoding << /BaseEncoding /WinAnsiEncoding /Differences [127 /section] >>";
    let win_ansi = "/Encoding /WinAnsiEncoding";
    assert_eq!(drawn(std::slice::from_ref(&unicode), win_ansi, &UNUSED), [30; 6]);
    assert_eq!(drawn(std::slice::from_ref(&unicode), named, &[0x7F, 0x81, 0x41]), [90, 30, 60]);
    assert_eq!(drawn(&[unicode], "/Encoding /MacRomanEncoding", &[0x7F, 0x41]), [0, 60]);
}

/// A subset that numbers its glyphs by the codes shown keeps them.
#[test]
fn test_a_glyph_the_program_has_at_the_code_is_drawn() {
    let by_code = Subtable {
        platform: 1,
        encoding: 0,
        map: vec![(0x7F, 2), (0x81, 3), (0xA5, 1)],
    };
    assert_eq!(
        drawn(&[by_code], "/Encoding /WinAnsiEncoding", &[0x7F, 0x81, 0x95]),
        [60, 90, 30]
    );
}

/// The code itself selects nothing in a program that maps characters: its Macintosh subtable has
/// the glyphs of another encoding there. Nor is a code that a subtable maps to no glyph one that
/// has a glyph.
#[test]
fn test_a_glyph_of_another_encoding_is_not_drawn() {
    let table = |platform, encoding, map: &[(u16, u16)]| Subtable {
        platform,
        encoding,
        map: map.to_vec(),
    };
    let unicode = table(3, 1, &[(0x2022, 1), (0x41, 2)]);
    let macintosh = table(1, 0, &[(0x81, 3), (0xA5, 1), (0x41, 2)]);
    let win_ansi = "/Encoding /WinAnsiEncoding";
    assert_eq!(drawn(&[macintosh, unicode], win_ansi, &[0x81, 0x7F, 0x41]), [30, 30, 60]);
    let without_a_bullet = table(3, 1, &[(0x41, 2)]);
    let with_one = table(1, 0, &[(0xA5, 1), (0x41, 2)]);
    assert_eq!(
        drawn(&[with_one, without_a_bullet], win_ansi, &[0x81, 0x95, 0x41]),
        [30, 30, 60]
    );
    let with_a_gap = table(1, 0, &[(0x80, 2), (0x81, 0), (0x82, 3), (0xA5, 1)]);
    assert_eq!(drawn(&[with_a_gap], win_ansi, &[0x81, 0x82]), [30, 90]);
}

/// The codes of a symbolic TrueType font are of the program alone, whatever its `/Encoding`
/// (§9.6.6.4).
#[test]
fn test_a_symbolic_font_has_no_bullet_for_a_code_it_lacks() {
    let symbols = Subtable {
        platform: 3,
        encoding: 0,
        map: vec![(0xF041, 2), (0xF0A5, 1)],
    };
    let codes = [0x81, 0x41, 0xA5];
    assert_eq!(
        drawn_with_flags(4, &[symbols], "/Encoding /WinAnsiEncoding", &codes),
        [0, 60, 30]
    );
}
