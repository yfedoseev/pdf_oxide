//! Whether two glyphs are one word or two follows the advance they are
//! drawn at: a 0.1 em gap before a word set in another font is a word gap,
//! whether that font is an unrelated face or the same family without the
//! subset tag; letters of a bold head drawn one by one with `TJ` pulls that
//! tracking takes back most of stay one word, with no space before a
//! closing parenthesis; and a copy of a line's end that a form draws
//! outside its box (so clipped away) opens no gap in the line the page
//! draws. All text is invented.

mod common;

use common::stream_page;

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;
use stream_page::{page, page_with_form, Font};

const MEDIA: [f32; 4] = [0.0, 0.0, 612.0, 792.0];

fn font(
    name: &'static str,
    face: &'static str,
    cid: bool,
    glyphs: &'static [(u32, f32, &'static str)],
) -> Font {
    Font {
        name,
        face,
        cid,
        glyphs,
        flags: 32,
        italic: 0.0,
        ascent: 900.0,
        descent: -200.0,
        cap: 700.0,
        bbox: [-100.0, -200.0, 1000.0, 900.0],
    }
}

const CALM: &[(u32, f32, &str)] = &[
    (0x41, 500.0, "c"),
    (0x42, 500.0, "a"),
    (0x43, 250.0, "l"),
    (0x44, 750.0, "m"),
];
const SEAS: &[(u32, f32, &str)] = &[(0x41, 500.0, "s"), (0x42, 500.0, "e"), (0x43, 500.0, "a")];

/// "calm" in one Type0 font at 12 pt with 0.01 em tracking, then, 0.1 em
/// past its end, "seas" in a second Type0 font named `second`.
fn two_faces(second: &'static str) -> String {
    let stream = "BT /F2 1 Tf 12 0 0 12 72 600 Tm 0.01 Tc <0041004200430044> Tj \
                  /F3 1 Tf 2.14 0 Td <0041004200430041> Tj ET\n";
    let fonts = [
        font("F2", "QRSTUV+Plainface", true, CALM),
        font("F3", second, true, SEAS),
    ];
    PdfDocument::from_bytes(page(stream, &fonts, MEDIA))
        .expect("open")
        .extract_text(0)
        .expect("text")
}

#[test]
fn test_a_word_gap_before_an_unrelated_face_is_kept() {
    let t = two_faces("Otherface");
    assert!(t.contains("calm seas"), "{t:?}");
}

#[test]
#[ignore = "open: the space between faces of one family, one subset-tagged, is lost"]
fn test_a_word_gap_before_the_same_family_without_its_subset_tag_is_kept() {
    let t = two_faces("Plainface");
    assert!(t.contains("calm seas"), "{t:?}");
}

const HEAD: &[(u32, f32, &str)] = &[
    (0x21, 722.0, "R"),
    (0x22, 556.0, "a"),
    (0x23, 333.0, "t"),
    (0x24, 556.0, "e"),
    (0x25, 278.0, "."),
    (0x26, 333.0, "("),
    (0x27, 333.0, ")"),
    (0x28, 778.0, "K"),
    (0x29, 611.0, "g"),
];
const CAPTION: &[(u32, f32, &str)] = &[
    (3, 278.0, " "),
    (0x100, 944.0, "W"),
    (0x101, 278.0, "i"),
    (0x102, 611.0, "n"),
    (0x103, 611.0, "d"),
    (0x104, 556.0, "s"),
    (0x105, 611.0, "p"),
    (0x106, 556.0, "e"),
    (0x107, 333.0, "("),
    (0x108, 333.0, ")"),
    (0x109, 600.0, "σ"),
];

/// A bold head "Rate." and its unit "(Kg)" under it, each letter pulled
/// apart by `TJ` and drawn back by negative tracking; a caption above them.
fn tracked_head() -> String {
    let stream = "\
BT /H1 1 Tf -0.05 Tc 8 0 0 8 200 700 Tm [<21> -100 <22> -110 <23> -105 <24> -115 <25>] TJ ET\n\
BT /H1 1 Tf -0.05 Tc 8 0 0 8 202 690 Tm [<26> -100 <28> -110 <29> -105 <27>] TJ ET\n\
BT /C1 1 Tf 8 0 0 8 180 720 Tm [<0100> 20 <0101> 0 <0102> -10 <0103> 0 <0003> 30 <0104> 0 \
<0105> -10 <0106> 0 <0106> 20 <0103> 0 <0003> 0 <0107> 10 <0109> 0 <0108>] TJ ET\n";
    let fonts = [
        font("H1", "Headface-Bold", false, HEAD),
        font("C1", "Captionface", true, CAPTION),
    ];
    PdfDocument::from_bytes(page(stream, &fonts, MEDIA))
        .expect("open")
        .extract_text(0)
        .expect("text")
}

#[test]
fn test_a_tightly_tracked_bold_head_reads_as_one_word() {
    let t = tracked_head();
    assert!(t.contains("Rate."), "{t:?}");
    assert!(t.contains("(Kg)"), "no space before the closing parenthesis: {t:?}");
}

#[test]
fn test_a_caption_with_small_pulls_keeps_its_words() {
    let t = tracked_head();
    assert!(t.contains("Wind speed (σ)"), "{t:?}");
}

const LINE: &[(u32, f32, &str)] = &[
    (0x21, 500.0, "k"),
    (0x22, 250.0, "i"),
    (0x23, 300.0, "t"),
    (0x24, 450.0, "e"),
    (0x25, 250.0, "."),
    (0x26, 333.0, "("),
    (0x27, 333.0, ")"),
    (0x28, 650.0, "R"),
    (0x29, 550.0, "o"),
    (0x2A, 550.0, "p"),
];
const LABEL: &[(u32, f32, &str)] = &[(0x21, 600.0, "b")];

/// "kite. (" then a bold "b" then ") Rope", each run starting where the
/// last ended; a form, shifted by the page, repeats ") Rope" outside its
/// own box.
fn line_with_clipped_copy() -> PdfDocument {
    let form = "BT /F1 9 Tf 1 0 0 1 430.45 305.2 Tm [<27> -250 <28292A24>] TJ ET\n";
    let stream = "\
q 1 0 0 1 -3.6 -5.2 cm /Fm0 Do Q\n\
BT /F1 9 Tf 1 0 0 1 400 300 Tm [<2122232425> -300 <26>] TJ\n\
/F2 9 Tf 1 0 0 1 421.45 300 Tm <21> Tj\n\
/F1 9 Tf 1 0 0 1 426.85 300 Tm [<27> -250 <28292A24>] TJ ET\n";
    let fonts = [
        font("F1", "Lineface", false, LINE),
        font("F2", "Lineface-Bold", false, LABEL),
    ];
    PdfDocument::from_bytes(page_with_form(
        stream,
        form,
        [100.0, 350.0, 400.0, 700.0],
        &fonts,
        MEDIA,
    ))
    .expect("open")
}

#[test]
fn test_a_clipped_copy_opens_no_gap_after_the_label_in_text() {
    let t = line_with_clipped_copy().extract_text(0).expect("text");
    assert!(t.contains("kite. (b) Rope"), "{t:?}");
}

#[test]
fn test_a_clipped_copy_opens_no_gap_after_the_bold_label_in_markdown() {
    let md = line_with_clipped_copy()
        .to_markdown(0, &ConversionOptions::default())
        .expect("md");
    assert!(!md.contains("** )"), "{md:?}");
    assert!(md.contains("(**b**) Rope"), "{md:?}");
}

#[test]
fn test_a_clipped_copy_is_not_read() {
    let t = line_with_clipped_copy().extract_text(0).expect("text");
    assert_eq!(t.matches("Rope").count(), 1, "{t:?}");
}
