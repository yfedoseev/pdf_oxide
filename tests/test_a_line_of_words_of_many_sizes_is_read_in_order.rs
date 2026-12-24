//! A line whose words each have a size of their own, as text recognised in a
//! scan has, is read along its baseline (ISO 32000-1 §9.4.4), and a note set
//! small in the margin beside a line is still read after it.

mod common;
use common::raw_pdf::one_page;
use pdf_oxide::PdfDocument;

/// The page's text, of `words` as (size, x, text) on one baseline.
fn read(words: &[(f32, f32, &str)]) -> String {
    let content: String = words
        .iter()
        .map(|(size, x, text)| format!("BT /F1 {size} Tf {x} 600 Td ({text}) Tj ET\n"))
        .collect();
    let pdf = one_page(
        "/Resources << /Font << /F1 5 0 R >> >>",
        &content,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Courier >>",
        Vec::new(),
    );
    let doc = PdfDocument::from_bytes(pdf).expect("opens");
    let text = doc.extract_text(0).expect("reads");
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

#[test]
fn test_a_small_first_word_stays_first() {
    // The commonest size is 9; the word after the small one is larger.
    for small in [5.0, 6.0, 7.0] {
        let text = read(&[
            (small, 56.0, "it"),
            (9.8, 67.0, "was"),
            (10.5, 88.6, "empty"),
            (9.0, 124.1, "she"),
            (8.6, 144.3, "did"),
            (8.8, 163.8, "not"),
        ]);
        assert_eq!(text, "it was empty she did not", "at {small}");
    }
}

#[test]
fn test_a_note_in_the_margin_is_read_after_the_line() {
    let text = read(&[
        (6.0, 80.0, "note"),
        (9.8, 110.0, "was"),
        (9.0, 132.0, "empty"),
        (9.0, 164.0, "she"),
        (9.0, 185.0, "did"),
        (9.0, 206.0, "not"),
        (9.0, 227.0, "wait there"),
    ]);
    assert_eq!(text, "was empty she did not wait there note");
}
