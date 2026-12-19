//! A character the embedded font cannot draw is reported, not silently
//! dropped.
//!
//! Text written in an embedded font is encoded as the font's glyph IDs. A
//! character the font has no glyph for was encoded as GID 0, `.notdef`: with
//! DejaVu Sans, `Hello 世界` wrote the CJK characters as nothing a reader shows
//! or extracts, and neither the build nor the document said so. The base-14
//! path already reports the characters it cannot encode; the embedded path
//! now does too.

use pdf_oxide::extractors::warnings::{drain_global_warnings, WarningCategory};
use pdf_oxide::writer::{DocumentBuilder, EmbeddedFont};

fn dropped_after_writing(text: &str) -> Vec<String> {
    let _ = drain_global_warnings();
    let font = EmbeddedFont::from_file("tests/fixtures/fonts/DejaVuSans.ttf").unwrap();
    let mut builder = DocumentBuilder::new().register_embedded_font("DejaVu", font);
    builder
        .a4_page()
        .font("DejaVu", 12.0)
        .at(72.0, 700.0)
        .text(text)
        .done();
    builder.build().expect("build");
    drain_global_warnings()
        .into_iter()
        .filter(|w| w.category == WarningCategory::GlyphDropped)
        .map(|w| w.message)
        .collect()
}

#[test]
fn test_characters_the_font_cannot_draw_are_reported() {
    let dropped = dropped_after_writing("Hello 世界");
    assert!(
        dropped.iter().any(|m| m.contains("U+4E16")),
        "no GlyphDropped warning named U+4E16: {dropped:?}"
    );
    // **The control.** Text the font covers raises nothing.
    assert!(dropped_after_writing("Hello Привет").is_empty());
}
