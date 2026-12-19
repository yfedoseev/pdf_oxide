//! Text drawn in a font resource the writer does not have is an error.
//!
//! `PageBuilder::add_embedded_text` looked the resource name up and, when it
//! was not registered, returned without drawing anything: `finish` succeeded,
//! the document was valid, and the text was gone. The page builder cannot
//! fail mid-chain, so the failure is kept and `finish` returns it.

use pdf_oxide::writer::{EmbeddedFont, PdfWriter};

#[test]
fn test_unregistered_font_resource_fails_the_build() {
    let mut writer = PdfWriter::new();
    writer
        .add_page(612.0, 792.0)
        .add_embedded_text("lost text", 72.0, 700.0, "NoSuchFont", 12.0);
    let Err(err) = writer.finish() else {
        panic!("text in an unknown font was dropped silently");
    };
    assert!(err.to_string().contains("NoSuchFont"), "{err}");
}

#[test]
fn test_registered_font_resource_builds() {
    let mut writer = PdfWriter::new();
    let font = EmbeddedFont::from_file("tests/fixtures/fonts/DejaVuSans.ttf").unwrap();
    let name = writer.register_embedded_font(font);
    writer
        .add_page(612.0, 792.0)
        .add_embedded_text("kept text", 72.0, 700.0, &name, 12.0);
    writer.finish().expect("a registered font builds");
}
