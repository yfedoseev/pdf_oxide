//! A page-text edit whose replacement is wider or narrower than the text it
//! replaces moves the glyphs after it in the same show operator by the
//! difference of the advances (ISO 32000-1:2008 §9.4.4), unless the caller asks
//! for them to stay where they stood: then a `TJ` displacement of that
//! difference is written after the replacement (§9.4.3), counting the glyph
//! widths, the character spacing `Tc` and the word spacing `Tw` on a space.

mod common;

use common::build_pdf_from_objects;
use pdf_oxide::editor::{DocumentEditor, TextEditLayout};
use pdf_oxide::PdfDocument;

/// A page showing `show` (a text-showing operator and what precedes it inside
/// BT) in Helvetica at 12 pt.
fn page(show: &str) -> Vec<u8> {
    let content = format!("BT /F1 12 Tf 72 700 Td 14 TL {show} ET");
    build_pdf_from_objects(&[
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
              /Resources << /Font << /F1 5 0 R >> >> >>"
                .to_vec(),
        ),
        (
            4,
            0,
            format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()).into_bytes(),
        ),
        (
            5,
            0,
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
                .to_vec(),
        ),
    ])
}

/// The left edge of the first `ch` drawn on the page.
fn left_of(pdf: Vec<u8>, ch: char) -> f32 {
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let chars = doc.extract_chars(0).unwrap();
    chars
        .iter()
        .find(|c| c.char == ch)
        .unwrap_or_else(|| panic!("{ch} not drawn"))
        .bbox
        .x
}

fn edited(show: &str, find: &str, replace: &str, layout: TextEditLayout) -> Vec<u8> {
    let mut editor = DocumentEditor::from_bytes(page(show)).unwrap();
    assert_eq!(
        editor
            .replace_page_text_with(0, find, replace, layout)
            .unwrap(),
        1
    );
    editor.save_to_bytes().unwrap()
}

/// Under every show operator, with Tc and Tw in effect, the text after a
/// longer and a shorter replacement keeps its place; with the default layout it
/// moves.
#[test]
fn test_the_text_after_an_edit_keeps_its_place_when_asked() {
    let shows = [
        "(xab yZ) Tj",
        "1 Tc 2 Tw (xab yZ) Tj",
        "[(xa) -120 (b yZ)] TJ",
        "(xab yZ) '",
        "3 0.5 (xab yZ) \"",
    ];
    for show in shows {
        let z_before = left_of(page(show), 'Z');
        for (find, replace) in [("ab y", "aWWW b y"), ("ab y", "y")] {
            let kept = left_of(edited(show, find, replace, TextEditLayout::KeepFollowingText), 'Z');
            assert!(
                (kept - z_before).abs() < 0.05,
                "{show}: {find:?} -> {replace:?} kept Z at {kept}, it stood at {z_before}"
            );
            let flowed = left_of(edited(show, find, replace, TextEditLayout::Flow), 'Z');
            assert!(
                (flowed - z_before).abs() > 1.0,
                "{show}: {find:?} -> {replace:?} under Flow left Z at {flowed}"
            );
        }
    }
}
