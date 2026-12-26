//! A slant of the text matrix, an italic made of an upright font, moves no
//! origin and changes no advance (ISO 32000-1:2008 §9.4.4), so a character's
//! box is the one it has without the slant.

use pdf_oxide::document::PdfDocument;
use pdf_oxide::layout::TextChar;

mod common;
use common::raw_pdf::{one_page, HELVETICA};

fn chars(content: &str) -> Vec<TextChar> {
    let font = "/Resources << /Font << /F1 5 0 R >> >>";
    let pdf = one_page(font, content, HELVETICA, vec![]);
    let doc = PdfDocument::from_bytes(pdf).expect("open");
    doc.extract_chars(0).expect("characters")
}

/// The characters shown under `matrix`, each with its box as x, y, width and
/// height in hundredths.
fn boxes(matrix: &str, shown: &str) -> Vec<(char, [i32; 4])> {
    chars(&format!("BT /F1 12 Tf {matrix} 100 400 Tm {shown} ET"))
        .iter()
        .map(|c| (c.char, [c.bbox.x, c.bbox.y, c.bbox.width, c.bbox.height]))
        .map(|(c, b)| (c, b.map(|v| (v * 100.0).round() as i32)))
        .collect()
}

#[test]
fn test_a_slanted_character_is_as_wide_as_its_advance() {
    let expected = [
        ('H', [10000, 40000, 866, 1200]),
        ('H', [10866, 40000, 866, 1200]),
        ('H', [11733, 40000, 866, 1200]),
    ];
    assert_eq!(boxes("1 0 0 1", "(HHH) Tj"), expected);
    assert_eq!(boxes("1 0 .33 1", "(HHH) Tj"), expected);
    assert_eq!(boxes("1 0 -.33 1", "(HHH) Tj"), expected);
}

#[test]
fn test_a_slant_leaves_the_box_of_turned_and_mirrored_text_alone() {
    // Each matrix without a slant, and with one along its own line.
    for (straight, slanted) in [
        ("0 1 -1 0", "0 1 -1 .33"),
        ("0 -1 1 0", "0 -1 1 -.33"),
        ("-1 0 0 -1", "-1 0 -.33 -1"),
        ("-1 0 0 1", "-1 0 -.33 1"),
        ("1 0 0 -1", "1 0 .33 -1"),
        (".6 .8 -.8 .6", ".6 .8 -.65 .8"),
    ] {
        let expected = boxes(straight, "(HH) Tj");
        assert_eq!(expected.len(), 2, "{straight}");
        assert_eq!(boxes(slanted, "(HH) Tj"), expected, "{slanted}");
    }
}

#[test]
fn test_the_space_of_a_gap_in_slanted_text_has_the_box_of_its_gap() {
    let expected = [
        ('H', [10000, 40000, 866, 1200]),
        (' ', [10866, 40000, 600, 1200]),
        ('H', [11466, 40000, 866, 1200]),
    ];
    assert_eq!(boxes("1 0 0 1", "[(H) -500 (H)] TJ"), expected);
    assert_eq!(boxes("1 0 .33 1", "[(H) -500 (H)] TJ"), expected);
}

/// Whether a clip hides a character is asked of its marks, which lean out of
/// its box: here only the leaning top is in the clip.
#[test]
fn test_a_slanted_character_whose_top_a_clip_shows_is_not_hidden() {
    let hidden = |matrix: &str| -> Vec<bool> {
        let content = format!("112 390 60 40 re W n BT /F1 12 Tf {matrix} 100 400 Tm (H) Tj ET");
        chars(&content).iter().map(|c| c.clipped).collect()
    };
    assert_eq!(hidden("1 0 0 1"), [true]);
    assert_eq!(hidden("1 0 3 1"), [false]);
}

/// A character is off the page when its marks are: here the box is left of
/// the page, and the leaning top is on it.
#[test]
fn test_a_slanted_character_whose_top_is_on_the_page_is_kept() {
    let shown = |matrix: &str| -> String {
        let content = format!("BT /F1 12 Tf {matrix} -14 400 Tm (H) Tj ET");
        chars(&content).iter().map(|c| c.char).collect()
    };
    assert_eq!(shown("1 0 1 1"), "H");
    assert_eq!(shown("1 0 0 1"), "");
    assert_eq!(shown("1 0 -1 1"), "");
}
