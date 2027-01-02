//! A marked-content sequence with an `/ActualText` is read as one text (ISO 32000-1:2008
//! §14.9.4), and may draw its glyphs on several lines and in several fonts. Who takes the
//! text away, or redacts where it was found, takes all of them away.

mod common;

use common::sized_page;
use pdf_oxide::editor::{DocumentEditor, SaveOptions};
use pdf_oxide::redaction::RedactionOptions;
use pdf_oxide::search::{SearchOptions, TextSearcher};
use pdf_oxide::PdfDocument;

/// What is drawn in the sequence, each after `Dear customer` on a line above and before
/// `Yours` on one below.
const DRAWN: [(&str, &str); 13] = [
    ("a line move", "(Account 078-) Tj 0 -14 Td (05-1120) Tj"),
    ("the next line", "14 TL (Account 078-) Tj T* (05-1120) Tj"),
    ("a matrix", "(Account 078-) Tj 1 0 0 1 300 600 Tm (05-1120) Tj"),
    ("a font", "(Account 078-) Tj /F1 9 Tf (05-1120) Tj"),
    ("a second array", "[(Account 078-)] TJ 0 -14 Td [(05) -20 (-1120)] TJ"),
    ("a number in an array", "(Account 078-) Tj [-9000 (05-1120)] TJ"),
    ("a turned line", "(Account 078-) Tj 0 1 -1 0 400 300 Tm (05-1120) Tj"),
    ("an empty string first", "() Tj 0 -14 Td (Account 078-05-1120) Tj"),
    ("a number first", "[-500] TJ 0 -14 Td (Account 078-05-1120) Tj"),
    ("an empty array first", "[] TJ 0 -14 Td (Account 078-05-1120) Tj"),
    (
        "an empty string and a move",
        "() Tj 300 -14 Td (Account 078-) Tj 0 -14 Td (05-1120) Tj",
    ),
    (
        "a smaller font after nothing",
        "() Tj /F1 9 Tf 0 -14 Td (Account 078-05-1120) Tj",
    ),
    (
        "a sequence inside",
        "/P <</MCID 0>> BDC (Account 078-) Tj EMC 0 -14 Td /P <</MCID 1>> BDC (05-1120) Tj EMC",
    ),
];

fn letter(drawn: &str) -> Vec<u8> {
    turned_letter(drawn, 0)
}

/// The letter on a page that is displayed turned by `degrees`.
fn turned_letter(drawn: &str, degrees: u32) -> Vec<u8> {
    let content = format!(
        "BT /F1 12 Tf 20 700 Td (Dear customer) Tj 0 -50 Td \
         /Span <</ActualText (Account number)>> BDC {drawn} EMC ET \
         BT /F1 12 Tf 20 560 Td (Yours) Tj ET"
    );
    sized_page(&content, (612.0, 792.0), &format!("/Rotate {degrees}"), "", &[])
}

/// Each way to draw the text, on an upright page and on turned ones.
fn letters() -> impl Iterator<Item = (String, Vec<u8>)> {
    DRAWN.into_iter().flat_map(|(how, drawn)| {
        [0, 90, 180, 270].map(|turn| (format!("{how}, turned {turn}"), turned_letter(drawn, turn)))
    })
}

/// The characters drawn on the page, whatever text stands for them.
fn drawn_on(bytes: Vec<u8>) -> String {
    let document = PdfDocument::from_bytes(bytes).expect("document");
    let content = document.get_page_content_data(0).expect("content");
    let content = String::from_utf8_lossy(&content).into_owned();
    // The strings of the content, in order.
    let mut text = String::new();
    let mut is_inside = false;
    for c in content.chars() {
        match c {
            '(' => is_inside = true,
            ')' => is_inside = false,
            c if is_inside => text.push(c),
            _ => {},
        }
    }
    text
}

fn save(editor: &mut DocumentEditor) -> Vec<u8> {
    let options = SaveOptions::full_rewrite();
    editor.save_to_bytes_with_options(options).expect("save")
}

#[test]
fn test_a_removed_element_leaves_none_of_its_lines() {
    for (how, bytes) in letters() {
        let mut editor = DocumentEditor::from_bytes(bytes).expect("editor");
        let mut page = editor.get_page(0).expect("page");
        let replaced: Vec<_> = page
            .find_text(|text| text.text() == "Account number")
            .iter()
            .map(|text| text.id())
            .collect();
        assert_eq!(replaced.len(), 1, "{how}");
        assert!(page.remove_element(replaced[0]), "{how}");
        editor.save_page(page).expect("save page");
        assert_eq!(drawn_on(save(&mut editor)), "Dear customerYours", "{how}");
    }
}

#[test]
fn test_the_boxes_of_a_match_are_where_its_glyphs_are() {
    for (how, bytes) in letters() {
        let document = PdfDocument::from_bytes(bytes.clone()).expect("document");
        let found = TextSearcher::search(&document, "Account number", &SearchOptions::default());
        let found = found.expect("search");
        assert_eq!(found.len(), 1, "{how}");
        let mut editor = DocumentEditor::from_bytes(bytes).expect("editor");
        for bbox in &found[0].span_boxes {
            let (right, top) = (bbox.x + bbox.width, bbox.y + bbox.height);
            let rect = [bbox.x, bbox.y, right, top];
            editor.add_redaction(0, rect, None).expect("redaction");
        }
        editor
            .apply_redactions_destructive(RedactionOptions::default())
            .expect("redact");
        assert_eq!(drawn_on(save(&mut editor)), "Dear customerYours", "{how}");
    }
}

/// On one line the text has the one box it had.
#[test]
fn test_a_text_on_one_line_has_one_box() {
    let bytes = letter("(Account 078-) Tj (05-1120) Tj");
    let document = PdfDocument::from_bytes(bytes).expect("document");
    let found = TextSearcher::search(&document, "Account number", &SearchOptions::default());
    let boxes: Vec<[i32; 4]> = found.expect("search")[0]
        .span_boxes
        .iter()
        .map(|b| [b.x, b.y, b.width, b.height].map(|n| n.round() as i32))
        .collect();
    assert_eq!(boxes, [[20, 650, 115, 12]]);
}

/// Takes away the one element of the page that reads `word`; what is drawn then.
fn drawn_without(bytes: &[u8], word: &str) -> String {
    let mut editor = DocumentEditor::from_bytes(bytes.to_vec()).expect("editor");
    let mut page = editor.get_page(0).expect("page");
    let found: Vec<_> = page
        .find_text(|text| text.text() == word)
        .iter()
        .map(|text| text.id())
        .collect();
    assert_eq!(found.len(), 1, "{word}");
    assert!(page.remove_element(found[0]));
    editor.save_page(page).expect("save page");
    drawn_on(save(&mut editor))
}

/// Two texts that touch, in sequences of their own, are two elements: each leaves the glyphs
/// of the other and the text they stand for, and is found where its own are.
#[test]
fn test_a_text_that_touches_another_is_taken_away_alone() {
    let content = "BT /F1 12 Tf 20 700 Td \
                   /Span <</MCID 0 /ActualText (Alpha)>> BDC [(078)] TJ EMC \
                   /Span <</MCID 1 /ActualText (Beta)>> BDC [(-05)] TJ EMC ET";
    for turn in [0, 90, 180, 270] {
        let bytes = sized_page(content, (612.0, 792.0), &format!("/Rotate {turn}"), "", &[]);
        assert_eq!(drawn_without(&bytes, "Alpha"), "Beta-05", "{turn}");
        assert_eq!(drawn_without(&bytes, "Beta"), "Alpha078", "{turn}");
        let document = PdfDocument::from_bytes(bytes).expect("document");
        for word in ["Alpha", "Beta"] {
            let found = TextSearcher::search(&document, word, &SearchOptions::default());
            let found = found.expect("search");
            let boxes: Vec<_> = found.iter().map(|found| found.span_boxes.len()).collect();
            assert_eq!(boxes, [1], "{word}, {turn}");
        }
    }
}

/// Two that are read as one element are taken away together.
#[test]
fn test_two_texts_read_as_one_are_taken_away_together() {
    let content = "BT /F1 12 Tf 20 700 Td /Span <</ActualText (Alpha)>> BDC (078) Tj EMC \
                   /F1 16 Tf /Span <</ActualText (Beta)>> BDC (-05) Tj EMC ET";
    for turn in [0, 90, 180, 270] {
        let bytes = sized_page(content, (612.0, 792.0), &format!("/Rotate {turn}"), "", &[]);
        assert_eq!(drawn_without(&bytes, "AlphaBeta"), "", "{turn}");
    }
}
