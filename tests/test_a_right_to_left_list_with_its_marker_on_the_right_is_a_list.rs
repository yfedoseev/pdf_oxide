//! A right-to-left list sets its marker on the right, and is a list all the
//! same, in its written order.
//!
//! List detection took the marker to be the first thing on the left of a line.
//! In Arabic or Hebrew text a line begins at the right, so the bullet stands
//! there, and a page of such items read as plain lines with a stray bullet
//! glyph among their words.

mod common;

use common::scripts::{type0_page, Placed, Script};
use pdf_oxide::PdfDocument;

fn page() -> (Vec<u8>, Vec<String>) {
    let words = Script::Arabic.words();
    let mut runs = Vec::new();
    let mut items = Vec::new();
    for k in 0..4 {
        let y = 700.0 - 24.0 * k as f32;
        let text = format!("{} {}", words[2 * k], words[2 * k + 1]);
        runs.push(Placed::right_aligned(540.0, y, 12.0, "\u{2022}".to_string()));
        runs.push(Placed::right_aligned(520.0, y, 12.0, text.clone()));
        items.push(text);
    }
    (type0_page(&runs, false), items)
}

#[test]
fn test_a_right_to_left_list_with_its_marker_on_the_right_is_a_list() {
    let (bytes, items) = page();
    let doc = PdfDocument::from_bytes(bytes).expect("open");
    let md = doc.to_markdown(0, &Default::default()).unwrap();
    let html = doc.to_html(0, &Default::default()).unwrap();
    assert_eq!(html.matches("<li").count(), 4, "four list items expected: {html}");
    for item in &items {
        assert!(md.contains(item.as_str()), "{item:?} missing from {md:?}");
        assert!(html.contains(item.as_str()), "{item:?} missing from {html}");
    }
    let order: Vec<_> = items.iter().map(|i| md.find(i.as_str()).unwrap()).collect();
    assert!(order.windows(2).all(|w| w[0] < w[1]), "items out of order: {md:?}");
    assert!(
        !md.contains('\u{2022}') && !html.contains('\u{2022}'),
        "a bullet glyph stayed in the text"
    );
}

#[test]
fn test_a_right_to_left_numbered_list_with_its_numbers_on_the_right_is_a_list() {
    let words = Script::Arabic.words();
    let mut runs = Vec::new();
    let mut items = Vec::new();
    for k in 0..4 {
        let y = 700.0 - 24.0 * k as f32;
        let text = format!("{} {}", words[2 * k], words[2 * k + 1]);
        let number = format!("{}.", Script::Arabic.number(k + 1));
        runs.push(Placed::right_aligned(540.0, y, 12.0, number));
        runs.push(Placed::right_aligned(515.0, y, 12.0, text.clone()));
        items.push(text);
    }
    let doc = PdfDocument::from_bytes(type0_page(&runs, false)).expect("open");
    let md = doc.to_markdown(0, &Default::default()).unwrap();
    let html = doc.to_html(0, &Default::default()).unwrap();
    assert_eq!(html.matches("<li").count(), 4, "four list items expected: {html:?}");
    let order: Vec<_> = items
        .iter()
        .map(|i| md.find(i.as_str()).expect("item"))
        .collect();
    assert!(order.windows(2).all(|w| w[0] < w[1]), "items out of order: {md:?}");
}
