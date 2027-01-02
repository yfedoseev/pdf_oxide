//! Text that is drawn off the line it is read on goes from where it is drawn when it is
//! taken away: an exponent, a footnote mark, a fraction, an initial several lines deep
//! (ISO 32000-1:2008 §9.3.7, §9.4.4).

mod common;

use common::sized_page;
use pdf_oxide::editor::{DocumentEditor, SaveOptions};
use pdf_oxide::PdfDocument;

/// The strings that are drawn on the page, one after the other.
fn drawn_on(bytes: Vec<u8>) -> String {
    let document = PdfDocument::from_bytes(bytes).expect("document");
    let content = document.get_page_content_data(0).expect("content");
    let content: String = content.iter().map(|&b| char::from(b)).collect();
    content
        .split('(')
        .skip(1)
        .map(|after| after.split(')').next().unwrap_or_default())
        .collect()
}

/// What is drawn once the one element that reads `word` is taken away.
fn drawn_without(content: &str, turn: u32, word: &str) -> String {
    let entries = format!("/Rotate {turn}");
    let bytes = sized_page(content, (612.0, 792.0), &entries, "", &[]);
    let mut editor = DocumentEditor::from_bytes(bytes).expect("editor");
    let mut page = editor.get_page(0).expect("page");
    let texts = page.find_text(|_| true);
    let read: Vec<String> = texts.iter().map(|text| text.text().to_string()).collect();
    let found: Vec<_> = texts
        .iter()
        .filter(|text| text.text().trim() == word)
        .map(|text| text.id())
        .collect();
    assert_eq!(found.len(), 1, "{turn}, {content}: {read:?}");
    assert!(page.remove_element(found[0]));
    editor.save_page(page).expect("save page");
    let saved = editor.save_to_bytes_with_options(SaveOptions::full_rewrite());
    drawn_on(saved.expect("save"))
}

#[test]
fn test_a_raised_number_goes_from_where_it_is_drawn() {
    for turn in [0, 90, 180, 270] {
        for rise in [3, 4, 5, 6] {
            for raised in [
                format!("/F1 7 Tf {rise} Ts (6) Tj"),
                format!("/F1 7 Tf 47.35 {rise} Td (6) Tj"),
            ] {
                let content = format!("BT /F1 12 Tf 20 700 Td (Area 10) Tj {raised} ET");
                assert_eq!(drawn_without(&content, turn, "6"), "Area 10", "{turn}, {raised}");
            }
        }
    }
}

#[test]
fn test_a_deep_initial_goes_from_where_it_is_drawn() {
    for turn in [0, 90, 180, 270] {
        for (lines, leading, size) in [(3, 14, 54), (4, 12, 64)] {
            let base = 700 - (lines - 1) * leading;
            let mut content = format!("BT /F1 {size} Tf 20 {base} Td (T) Tj ET ");
            for line in 0..lines + 2 {
                let (x, y) = (if line < lines { 64 } else { 20 }, 700 - line * leading);
                content += &format!("BT /F1 10 Tf {x} {y} Td (here is text of a line) Tj ET ");
            }
            let left = "here is text of a line".repeat(lines as usize + 2);
            assert_eq!(drawn_without(&content, turn, "T"), left, "{turn}, {lines}");
        }
    }
}
