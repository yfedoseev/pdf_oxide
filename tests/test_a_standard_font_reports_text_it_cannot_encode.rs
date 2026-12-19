//! Text written in a standard font that WinAnsiEncoding cannot carry is
//! reported, and the same text in an embedded Unicode font round-trips.
//!
//! A standard-14 font is a simple font whose codes are WinAnsiEncoding
//! (ISO 32000-1 §9.6.6.4); a code point outside it has no code there and is
//! written as `?`. Doing that with a successful build and nothing said left
//! the caller unable to tell substituted text from the text they gave. The
//! build now raises a `GlyphDropped` warning naming the code point; an
//! embedded font (§9.7, Identity-H with a ToUnicode map) carries the text.

use pdf_oxide::extractors::warnings::{drain_global_warnings, WarningCategory};
use pdf_oxide::writer::{DocumentBuilder, EmbeddedFont};
use pdf_oxide::PdfDocument;

const TEXT: &str = "Alpha \u{3b1}\u{3b2}\u{3b3} \u{416}\u{430}";

fn build(embedded: bool) -> (Vec<u8>, Vec<String>) {
    let _ = drain_global_warnings();
    let mut builder = DocumentBuilder::new();
    let font = if embedded {
        let font = EmbeddedFont::from_file("tests/fixtures/fonts/DejaVuSans.ttf").unwrap();
        builder = builder.register_embedded_font("DejaVu", font);
        "DejaVu"
    } else {
        "Helvetica"
    };
    builder
        .a4_page()
        .font(font, 12.0)
        .at(72.0, 700.0)
        .text(TEXT)
        .done();
    let bytes = builder.build().expect("build");
    let dropped = drain_global_warnings()
        .into_iter()
        .filter(|w| w.category == WarningCategory::GlyphDropped)
        .map(|w| w.message)
        .collect();
    (bytes, dropped)
}

#[test]
fn test_greek_in_a_standard_font_is_reported_by_code_point() {
    let (_, dropped) = build(false);
    assert!(
        dropped
            .iter()
            .any(|m| m.contains("U+03B1") && m.contains("WinAnsiEncoding")),
        "no GlyphDropped warning named U+03B1: {dropped:?}"
    );
}

#[test]
fn test_the_same_text_in_an_embedded_font_round_trips_without_a_report() {
    let (bytes, dropped) = build(true);
    assert!(dropped.is_empty(), "{dropped:?}");
    let doc = PdfDocument::from_bytes(bytes).unwrap();
    let text = doc.extract_text(0).unwrap();
    assert!(text.contains("\u{3b1}\u{3b2}\u{3b3}"), "{text:?}");
    assert!(text.contains("\u{416}\u{430}"), "{text:?}");
}
