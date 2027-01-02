//! The box of a space reaches below the baseline, where the letters beside it do not. An
//! area just under a line takes its spaces, and the words of the line are to stay where
//! they are, also in a font that has its space at another code than 32.

mod common;

use common::{build_pdf_from_objects, stream_body};
use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::PdfDocument;

/// A page that shows `text` in Helvetica, which has a space at code 160 too.
fn page(text: &str) -> Vec<u8> {
    build_pdf_from_objects(&[
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 200] /Contents 4 0 R \
              /Resources << /Font << /F 5 0 R >> >> >>"
                .to_vec(),
        ),
        (
            4,
            0,
            stream_body("", format!("BT /F 20 Tf 50 100 Td ({text}) Tj ET").as_bytes()),
        ),
        (
            5,
            0,
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica \
              /Encoding /WinAnsiEncoding >>"
                .to_vec(),
        ),
    ])
}

/// The words of the line, each with where it begins in whole points, after `area` is redacted.
fn words_left(text: &str, area: [f32; 4]) -> Vec<(String, i32)> {
    let mut editor = DocumentEditor::from_bytes(page(text)).expect("opened");
    editor.add_redaction(0, area, None).expect("added");
    editor
        .apply_redactions_destructive(Default::default())
        .expect("redacted");
    let saved = editor.save_to_bytes().expect("saved");
    let document = PdfDocument::from_bytes(saved).expect("opened again");
    let words = document.extract_words(0).expect("words");
    words
        .into_iter()
        .map(|word| (word.text, word.bbox.x.round() as i32))
        .collect()
}

#[test]
fn test_words_over_a_redacted_area_stay_apart_whatever_code_their_space_has() {
    let under = [0.0, 80.0, 300.0, 98.0];
    let words = vec![
        ("one".to_string(), 50),
        ("sum".to_string(), 89),
        ("more".to_string(), 132),
    ];
    for text in ["one sum more", "one\\240sum\\240more"] {
        assert_eq!(words_left(text, under), words, "{text}");
    }
}

/// A space beside a removed word goes with it: what follows is moved to the area.
#[test]
fn test_a_space_beside_a_removed_word_keeps_nothing_in_place() {
    let on_the_word = [88.0, 80.0, 110.0, 120.0];
    let left = words_left("one sum more", on_the_word);
    assert_eq!(words_left("one\\240sum\\240more", on_the_word), left);
    assert_eq!(
        left.iter()
            .map(|(word, _)| word.as_str())
            .collect::<Vec<_>>(),
        ["one", "more"]
    );
}
