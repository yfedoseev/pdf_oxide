//! A span ends where the fill colour changes, so its colour is true for all of
//! its text.
//!
//! Two runs in one font and size but different colours were one span that
//! reported the first run's colour, while the characters of the later run
//! reported their own; a grey label and a green value touching read as one
//! word.

mod common;

use common::one_page;
use pdf_oxide::PdfDocument;

fn page() -> Vec<u8> {
    one_page(
        "BT 0 g /F1 10 Tf 72 696 Td (Closing balance: ) Tj 0.8 0 0 rg (-1,250.00) Tj ET \
         BT 0.5 g /F1 10 Tf 72 680 Td (Status:) Tj 0 0.5 0 rg (OVERDUE) Tj ET \
         BT 0 g /F1 10 Tf 72 664 Td (Pay online at ) Tj 0 0 0.8 rg (www.example.com) Tj 0 g ( before the due date.) Tj ET",
    )
}

#[test]
fn test_a_span_ends_where_the_fill_color_changes() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let spans = doc.extract_spans(0).unwrap();
    let find = |t: &str| {
        spans
            .iter()
            .find(|s| s.text.trim() == t)
            .unwrap_or_else(|| {
                panic!("no span {t:?} in {:?}", spans.iter().map(|s| &s.text).collect::<Vec<_>>())
            })
    };
    let red = find("-1,250.00");
    assert!((red.color.r - 0.8).abs() < 0.01 && red.color.g < 0.01, "{:?}", red.color);
    let green = find("OVERDUE");
    assert!((green.color.g - 0.5).abs() < 0.01 && green.color.r < 0.01, "{:?}", green.color);
    let blue = find("www.example.com");
    assert!((blue.color.b - 0.8).abs() < 0.01, "{:?}", blue.color);
    let grey = find("Status:");
    assert!((grey.color.r - 0.5).abs() < 0.01, "{:?}", grey.color);
}

#[test]
fn test_a_colour_set_with_the_colour_space_operators_ends_the_span_too() {
    // `cs` and `sc` instead of `rg`: the same change of colour.
    let doc = PdfDocument::from_bytes(one_page(
        "BT /F1 10 Tf 72 696 Td /DeviceRGB cs 0 0 0 sc (Total: ) Tj 0.8 0 0 sc (-12.50) Tj ET",
    ))
    .expect("open");
    let spans = doc.extract_spans(0).unwrap();
    let red = spans
        .iter()
        .find(|s| s.text.trim() == "-12.50")
        .unwrap_or_else(|| {
            panic!("no span: {:?}", spans.iter().map(|s| &s.text).collect::<Vec<_>>())
        });
    assert!((red.color.r - 0.8).abs() < 0.01, "{:?}", red.color);
}
