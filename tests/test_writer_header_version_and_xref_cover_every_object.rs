//! The writer only emits a header version the format defines, and its
//! cross-reference table describes every object number exactly where that
//! object starts.

use pdf_oxide::elements::{ColorSpace, ContentElement, ImageContent, ImageFormat};
use pdf_oxide::geometry::Rect;
use pdf_oxide::writer::{EmbeddedFont, PdfWriter, PdfWriterConfig};

fn config_with_version(version: &str) -> PdfWriterConfig {
    PdfWriterConfig {
        version: version.to_string(),
        ..PdfWriterConfig::default()
    }
}

fn one_page(config: PdfWriterConfig) -> pdf_oxide::error::Result<Vec<u8>> {
    let mut writer = PdfWriter::with_config(config);
    writer
        .add_page(200.0, 200.0)
        .add_text("x", 10.0, 10.0, "Helvetica", 12.0);
    writer.finish()
}

#[test]
fn test_unknown_header_versions_are_rejected() {
    for bad in [
        "abc",
        "2",
        "",
        "1.7\n%injected",
        "1.8",
        "1.",
        "1.77",
        " 1.4",
        "2.0\n%injected",
        "2.1",
        "3.0",
    ] {
        assert!(one_page(config_with_version(bad)).is_err(), "{bad:?} must be refused");
    }
}

#[test]
fn test_defined_header_versions_are_written_verbatim() {
    for good in [
        "1.0", "1.1", "1.2", "1.3", "1.4", "1.5", "1.6", "1.7", "2.0",
    ] {
        let bytes = one_page(config_with_version(good)).expect(good);
        assert!(bytes.starts_with(format!("%PDF-{good}\n").as_bytes()), "{good}");
    }
}

/// Every xref entry points at the start of the object with its own number.
fn assert_xref_is_positional(bytes: &[u8]) {
    let text = String::from_utf8_lossy(bytes).into_owned();
    let xref_at = text.rfind("\nxref\n").expect("xref") + 1;
    let mut lines = text[xref_at..].lines();
    assert_eq!(lines.next(), Some("xref"));
    let count: usize = lines
        .next()
        .unwrap()
        .strip_prefix("0 ")
        .unwrap()
        .parse()
        .unwrap();
    assert!(lines.next().unwrap().ends_with(" f "), "object 0 is free");
    for id in 1..count {
        let entry = lines.next().unwrap_or_else(|| panic!("entry {id} missing"));
        let offset: usize = entry[..10].parse().unwrap();
        let expected = format!("{id} 0 obj");
        assert!(
            bytes[offset..].starts_with(expected.as_bytes()),
            "entry {id} points at {:?}",
            String::from_utf8_lossy(&bytes[offset..offset + 12.min(bytes.len() - offset)])
        );
    }
    assert!(lines.next().unwrap().starts_with("trailer"));
}

#[test]
fn test_xref_entry_n_describes_object_n_in_a_feature_rich_document() {
    let mut writer = PdfWriter::with_config(
        PdfWriterConfig::default()
            .tagged_pdf_ua1()
            .with_language("en-US"),
    );
    let font = EmbeddedFont::from_file("tests/fixtures/fonts/DejaVuSans.ttf").expect("font");
    let name = writer.register_embedded_font(font);
    {
        let mut page = writer.add_page(200.0, 200.0);
        page.add_text("plain", 10.0, 150.0, "Helvetica", 12.0)
            .add_embedded_text("embedded", 10.0, 120.0, &name, 12.0)
            .link(Rect::new(10.0, 10.0, 50.0, 20.0), "https://example.com")
            .text_field("name", Rect::new(10.0, 60.0, 80.0, 20.0));
        let mut image = ImageContent::new(
            Rect::new(100.0, 100.0, 40.0, 40.0),
            ImageFormat::Raw,
            vec![7u8; 12],
            2,
            2,
        );
        image.color_space = ColorSpace::RGB;
        image.soft_mask = Some(vec![255, 0, 255, 0]);
        page.add_element(&ContentElement::Image(image));
    }
    let bytes = writer.finish().expect("finish");
    assert_xref_is_positional(&bytes);
}
