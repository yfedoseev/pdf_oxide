//! A page object that cannot be parsed leaves its position in the page tree:
//! the pages after it keep their indices, and the damaged page is an error (or
//! empty text), never the text of the next page.

use pdf_oxide::writer::DocumentBuilder;
use pdf_oxide::PdfDocument;

/// Three pages, the second one's object header (`N 0 obj`) damaged in place.
fn damaged_middle_page() -> Vec<u8> {
    let mut b = DocumentBuilder::new();
    b.letter_page()
        .heading(1, "First Page")
        .paragraph("Alpha beta gamma.")
        .done();
    b.letter_page()
        .heading(1, "Second Page")
        .paragraph("The quick brown fox.")
        .done();
    b.letter_page()
        .heading(1, "Third Page")
        .paragraph("Conclusion.")
        .done();
    let mut bytes = b.build().expect("build");
    let s = String::from_utf8_lossy(&bytes).into_owned();
    let kids = &s[s.find("/Kids [").expect("kids") + 7..];
    let page2: u32 = kids
        .split_whitespace()
        .nth(3)
        .expect("page 2")
        .parse()
        .expect("number");
    let from = format!("\n{page2} 0 obj");
    let at = s.find(&from).expect("header");
    bytes[at..at + from.len()].copy_from_slice(format!("\n{page2} 0 xxx").as_bytes());
    bytes
}

#[test]
fn test_the_page_after_a_damaged_one_keeps_its_index() {
    let doc = PdfDocument::from_bytes(damaged_middle_page()).expect("open");
    assert_eq!(doc.page_count().expect("count"), 3);
    let third = doc
        .extract_text(2)
        .expect("the third page is still the third");
    assert!(third.contains("Third Page"), "{third:?}");
    let first = doc.extract_text(0).expect("first");
    assert!(first.contains("First Page"), "{first:?}");
}

#[test]
fn test_a_damaged_page_is_never_another_pages_text() {
    let doc = PdfDocument::from_bytes(damaged_middle_page()).expect("open");
    match doc.extract_text(1) {
        Err(_) => {},
        Ok(t) => assert!(
            !t.contains("Third Page") && !t.contains("Conclusion"),
            "the damaged page returned the next page's text: {t:?}"
        ),
    }
}
