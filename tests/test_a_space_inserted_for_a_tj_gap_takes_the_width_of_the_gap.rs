//! A space a span inserts for a `TJ` gap takes the width of the gap it stands
//! for, so a span's `char_widths` add up to its box and place every character
//! where the words and characters of the page place it.

mod common;

use common::one_page;
use pdf_oxide::PdfDocument;

fn page() -> Vec<u8> {
    one_page(
        "BT /F1 10 Tf 72 696 Td [(Opening)-420(balance)-420(as)-420(on)-420(01-04-2025:)-420(12,450.00)] TJ ET",
    )
}

#[test]
fn test_a_space_inserted_for_a_tj_gap_takes_the_width_of_the_gap() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let spans = doc.extract_spans(0).unwrap();
    let span = spans
        .iter()
        .find(|s| s.text.starts_with("Opening"))
        .expect("the line");
    let sum: f32 = span.char_widths.iter().sum();
    assert!(
        (sum - span.bbox.width).abs() < 0.5,
        "char_widths add up to {sum}, the box is {} wide: {:?}",
        span.bbox.width,
        span.char_widths
    );
    for (c, w) in span.text.chars().zip(&span.char_widths) {
        if c == ' ' {
            assert!((w - 4.2).abs() < 0.2, "a space of {w} for a gap of 4.2");
        }
    }
}

#[test]
fn test_the_widths_of_a_span_place_every_character_where_the_characters_are() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let span = doc
        .extract_spans(0)
        .unwrap()
        .into_iter()
        .find(|s| s.text.starts_with("Opening"))
        .expect("the line");
    let chars = doc.extract_chars(0).unwrap();
    // The last character: its x from the widths, against the one extract_chars gives.
    let prefix: f32 = span.char_widths[..span.char_widths.len() - 1].iter().sum();
    let from_widths = span.bbox.x + prefix;
    let last = span.text.chars().last().unwrap();
    let placed = chars
        .iter()
        .rev()
        .find(|c| c.char == last)
        .expect("the character");
    assert!(
        (from_widths - placed.bbox.x).abs() < 0.5,
        "widths place it at {from_widths}, extract_chars at {}",
        placed.bbox.x
    );
}
