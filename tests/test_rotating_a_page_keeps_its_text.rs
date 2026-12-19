//! Rotating a page for display does not change the text extracted from it.
//!
//! `/Rotate` says how a viewer turns the page (ISO 32000-1 Table 30); the
//! content stream, and so the words and their order, are unchanged. After
//! `rotate_page_by(0, 90)` and a save, the page's text came out different:
//! a hyphen wrap that had been joined was left split, and a running header
//! moved into the middle of the body. The page's sideways margin stamp (as
//! arXiv sets one) was turned into the displayed frame while the body was
//! not, so the two were ordered as if they shared one, and the stamp landed
//! between the halves of a hyphenated word.

mod common;

use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::PdfDocument;

fn page() -> Vec<u8> {
    let mut content = String::from("BT /F1 9 Tf 72 760 Td (Journal of Examples, Vol. 3) Tj ET\n");
    // Body text down the whole page, so the stamp, wherever a frame puts
    // it, lands beside some line of it; one word is hyphen-wrapped.
    for i in 0..44 {
        let line = match i {
            20 => "and every result reported here comes from computer-".to_string(),
            21 => "assisted methods applied to each course in the study.".to_string(),
            _ => format!("Line {i} of the body text runs across the page width here."),
        };
        content.push_str(&format!("BT /F1 11 Tf 72 {} Td ({line}) Tj ET\n", 740 - i * 15));
    }
    content.push_str("BT /F1 9 Tf 300 40 Td (7) Tj ET\n");
    // A margin stamp set sideways, reading bottom to top.
    content.push_str(
        "BT /F1 10 Tf 0 1 -1 0 32 232 Tm (arXiv:2401.00001v2 [math.DS] 5 Aug 2024) Tj ET\n",
    );
    common::one_page(&content)
}

fn text(bytes: Vec<u8>) -> String {
    PdfDocument::from_bytes(bytes)
        .unwrap()
        .extract_text(0)
        .unwrap()
}

#[test]
fn test_a_page_rotated_for_display_extracts_the_same_text() {
    let original = page();
    let before = text(original.clone());

    let mut editor = DocumentEditor::from_bytes(original).unwrap();
    editor.rotate_page_by(0, 90).unwrap();
    let after = text(editor.save_to_bytes().unwrap());

    assert_eq!(before, after);
}
