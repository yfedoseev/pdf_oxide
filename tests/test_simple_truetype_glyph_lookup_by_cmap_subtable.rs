//! The renderer picks a simple TrueType font's glyphs as §9.6.6.4 sets out.
//!
//! ISO 32000-1:2008 §9.6.6.4:
//! - A symbolic font with a (3,0) subtable: the codes of the subtable lie in
//!   0x0000–0x00FF or 0xF000–0xF0FF (or 0xF100…, 0xF200…), and each byte of
//!   the string is prefixed with the high byte of that range.
//! - A non-symbolic font with a named encoding and a (1,0) subtable: the code
//!   is mapped to its glyph name through the encoding, the name to its Mac OS
//!   Roman code (Annex D), and that code is looked up in (1,0).
//!
//! The renderer took a font with only a (3,0) subtable for one without a
//! usable cmap and painted a substitute face, and indexed (1,0) by the raw
//! code. Each glyph of the test font is a box of its own width, so the ink a
//! render leaves tells which glyph was painted.
#![cfg(feature = "rendering")]

#[path = "common/truetype.rs"]
mod truetype;

use pdf_oxide::rendering::{render_page, RenderOptions};
use pdf_oxide::PdfDocument;
use truetype::{font, page, Glyph, Subtable};

const SYMBOLIC: u32 = 4;
const NONSYMBOLIC: u32 = 32;

/// Glyph 1 is a narrow box, glyph 2 a wide one.
const GLYPHS: [Glyph; 3] = [
    Glyph {
        name: ".notdef",
        ink: 0,
    },
    Glyph {
        name: "narrow",
        ink: 150,
    },
    Glyph {
        name: "wide",
        ink: 600,
    },
];

/// Dark pixels on the rendered page.
fn ink(pdf: Vec<u8>) -> usize {
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let img = render_page(&doc, 0, &RenderOptions::with_dpi(72).as_raw()).unwrap();
    img.data
        .chunks(4)
        .filter(|p| u32::from(p[0]) + u32::from(p[1]) + u32::from(p[2]) < 3 * 128)
        .count()
}

/// The ink of a box `width` font units wide drawn at 100 pt: width/10 by 70
/// pixels at 72 dpi.
fn box_ink(width: usize) -> usize {
    width / 10 * 70
}

fn assert_painted_wide(pdf: Vec<u8>) {
    let got = ink(pdf);
    let want = box_ink(600);
    assert!(
        got.abs_diff(want) <= want / 10,
        "expected the wide glyph (~{want} px of ink), got {got} px"
    );
}

#[test]
fn test_symbolic_font_with_only_a_3_0_subtable_in_the_f0_range() {
    let f = font(
        &GLYPHS,
        &[Subtable {
            platform: 3,
            encoding: 0,
            map: vec![(0xF041, 2), (0xF042, 1)],
        }],
    );
    assert_painted_wide(page(&f, SYMBOLIC, "", b"A"));
}

#[test]
fn test_symbolic_font_with_only_a_3_0_subtable_in_the_byte_range() {
    let f = font(
        &GLYPHS,
        &[Subtable {
            platform: 3,
            encoding: 0,
            map: vec![(0x0041, 2), (0x0042, 1)],
        }],
    );
    assert_painted_wide(page(&f, SYMBOLIC, "", b"A"));
}

#[test]
fn test_symbolic_font_prefers_3_0_over_1_0() {
    // §9.6.6.4: (3,0) is looked up first; (1,0) only if there is no (3,0).
    let f = font(
        &GLYPHS,
        &[
            Subtable {
                platform: 1,
                encoding: 0,
                map: vec![(0x41, 1)],
            },
            Subtable {
                platform: 3,
                encoding: 0,
                map: vec![(0xF041, 2)],
            },
        ],
    );
    assert_painted_wide(page(&f, SYMBOLIC, "", b"A"));
}

#[test]
fn test_nonsymbolic_font_with_only_1_0_goes_through_the_encoding_and_mac_roman() {
    // WinAnsiEncoding 0x92 is quoteright; quoteright is Mac OS Roman 0xD5.
    let f = font(
        &GLYPHS,
        &[Subtable {
            platform: 1,
            encoding: 0,
            map: vec![(0xD5, 2), (0x92, 1)],
        }],
    );
    assert_painted_wide(page(&f, NONSYMBOLIC, "/Encoding /WinAnsiEncoding", &[0x92]));
}

#[test]
fn test_nonsymbolic_font_with_3_1_maps_the_code_by_its_unicode_value() {
    // The control for the (3,1) path: WinAnsi 0x92 is U+2019.
    let f = font(
        &GLYPHS,
        &[Subtable {
            platform: 3,
            encoding: 1,
            map: vec![(0x2019, 2), (0x0092, 1)],
        }],
    );
    assert_painted_wide(page(&f, NONSYMBOLIC, "/Encoding /WinAnsiEncoding", &[0x92]));
}

/// A (3,1) subtable that maps some other character, so the code shown is one
/// it does not cover.
fn unicode_subtable_without_the_code() -> Subtable {
    Subtable {
        platform: 3,
        encoding: 1,
        map: vec![(0x005A, 1)],
    }
}

#[test]
fn test_nonsymbolic_code_missing_from_3_1_is_looked_up_in_1_0() {
    let f = font(
        &GLYPHS,
        &[
            Subtable {
                platform: 1,
                encoding: 0,
                map: vec![(0x41, 2)],
            },
            unicode_subtable_without_the_code(),
        ],
    );
    assert_painted_wide(page(&f, NONSYMBOLIC, "/Encoding /WinAnsiEncoding", b"A"));
}

/// `.notdef`, a narrow box named `Z`, and a wide one named by the test. The
/// boxes of `.notdef` drawn once for each character of a code do not add up
/// to the wide one.
fn glyphs_with_a_wide(name: &'static str) -> [Glyph; 3] {
    [
        Glyph {
            name: ".notdef",
            ink: 100,
        },
        Glyph {
            name: "Z",
            ink: 150,
        },
        Glyph { name, ink: 600 },
    ]
}

#[test]
fn test_nonsymbolic_code_no_subtable_maps_is_looked_up_by_glyph_name() {
    // §9.6.6.4: a glyph name the subtables lead to no glyph for is looked up
    // in the program's `post` table. WinAnsi 0x80 is Euro.
    let f = font(&glyphs_with_a_wide("Euro"), &[unicode_subtable_without_the_code()]);
    assert_painted_wide(page(&f, NONSYMBOLIC, "/Encoding /WinAnsiEncoding", &[0x80]));
}

#[test]
fn test_a_code_read_as_several_characters_is_drawn_once_by_its_glyph_name() {
    let f = font(&glyphs_with_a_wide("ffi"), &[unicode_subtable_without_the_code()]);
    let encoding = "/Encoding << /BaseEncoding /WinAnsiEncoding /Differences [65 /ffi] >>";
    assert_painted_wide(page(&f, NONSYMBOLIC, encoding, b"A"));
}

#[test]
fn test_a_code_the_program_has_no_glyph_for_draws_its_notdef() {
    let f = font(&glyphs_with_a_wide("Euro"), &[unicode_subtable_without_the_code()]);
    let got = ink(page(&f, NONSYMBOLIC, "/Encoding /WinAnsiEncoding", b"A"));
    let want = box_ink(100);
    assert!(got.abs_diff(want) <= want / 10, "expected .notdef (~{want} px), got {got} px");
}

#[test]
fn test_a_code_some_of_whose_characters_are_mapped_is_drawn_whole_and_once() {
    // The code is read as `ffi`; the Unicode subtable maps one of the letters
    // to the narrow glyph, which is not drawn beside the code's own.
    for letter in [0x0066, 0x0069] {
        let f = font(
            &glyphs_with_a_wide("ffi"),
            &[Subtable {
                platform: 3,
                encoding: 1,
                map: vec![(letter, 1)],
            }],
        );
        let encoding = "/Encoding << /BaseEncoding /WinAnsiEncoding /Differences [65 /ffi] >>";
        assert_painted_wide(page(&f, NONSYMBOLIC, encoding, b"A"));
    }
}

#[test]
fn test_an_accent_without_a_glyph_does_not_draw_its_letter_again() {
    // Two codes, a letter and a combining accent; the program has the letter
    // alone. What is added for the accent is at most its .notdef.
    let f = font(
        &glyphs_with_a_wide("e"),
        &[
            Subtable {
                platform: 1,
                encoding: 0,
                map: vec![(0x65, 2)],
            },
            Subtable {
                platform: 3,
                encoding: 1,
                map: vec![(0x65, 2)],
            },
        ],
    );
    let encoding = "/Encoding << /BaseEncoding /WinAnsiEncoding /Differences [66 /acutecomb] >>";
    let got = ink(page(&f, NONSYMBOLIC, encoding, b"eB"));
    let most = box_ink(600) + box_ink(100);
    assert!(got <= most + most / 20, "expected at most {most} px, got {got} px");
}
