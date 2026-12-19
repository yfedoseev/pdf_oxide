//! A CFF-flavoured OpenType program embedded by the writer is the whole sfnt
//! file, so its font-file stream must be labelled `/OpenType`, not as a bare
//! compact font program.

use pdf_oxide::object::{Object, ObjectRef};
use pdf_oxide::writer::{DocumentBuilder, EmbeddedFont, PdfWriter, PdfWriterConfig};
use pdf_oxide::PdfDocument;
use std::collections::HashMap;

/// Every font-file stream in the file (a `/Length1` or font `/Subtype`
/// marker), paired with its decoded bytes.
fn font_file_streams(pdf: Vec<u8>) -> Vec<(HashMap<String, Object>, Vec<u8>)> {
    let doc = PdfDocument::from_bytes(pdf).expect("parse");
    let size = doc
        .trailer()
        .as_dict()
        .and_then(|d| d.get("Size"))
        .and_then(|o| o.as_integer())
        .expect("trailer /Size") as u32;
    let mut out = Vec::new();
    for id in 1..size {
        let Ok(obj) = doc.load_object(ObjectRef::new(id, 0)) else {
            continue;
        };
        if let (Object::Stream { dict, .. }, Ok(data)) = (&obj, obj.decode_stream_data()) {
            let is_font_file = dict.contains_key("Length1")
                || matches!(dict.get("Subtype"), Some(Object::Name(n)) if n == "OpenType" || n == "CIDFontType0C");
            if is_font_file {
                out.push((dict.clone(), data));
            }
        }
    }
    out
}

fn document_with(font: EmbeddedFont, text: &str) -> Vec<u8> {
    let mut builder = DocumentBuilder::new().register_embedded_font("Embedded", font);
    builder
        .a4_page()
        .font("Embedded", 12.0)
        .at(72.0, 700.0)
        .text(text)
        .done();
    builder.build().expect("build")
}

#[test]
fn test_cff_opentype_font_program_is_labelled_opentype() {
    let font = EmbeddedFont::from_file("tests/fixtures/fonts/StandardSymbolsPS.otf")
        .expect("fixture font");
    let streams = font_file_streams(document_with(font, "\u{03b1}\u{03b2}"));
    let (dict, data) = streams
        .iter()
        .find(|(d, _)| !d.contains_key("Length1"))
        .expect("a FontFile3 stream");
    assert!(
        matches!(dict.get("Subtype"), Some(Object::Name(n)) if n == "OpenType"),
        "subtype: {:?}",
        dict.get("Subtype")
    );
    assert!(data.starts_with(b"OTTO"), "the embedded program is still the sfnt file");
}

#[test]
fn test_truetype_font_program_keeps_font_file2_with_length1() {
    let font = EmbeddedFont::from_file("tests/fixtures/fonts/DejaVuSans.ttf").expect("fixture");
    let streams = font_file_streams(document_with(font, "Hello"));
    assert_eq!(streams.len(), 1);
    let (dict, data) = &streams[0];
    assert!(dict.contains_key("Length1"));
    assert!(!dict.contains_key("Subtype"));
    assert!(!data.starts_with(b"OTTO"));
}

fn writer_output(font_path: &str, version: &str) -> Vec<u8> {
    let config = PdfWriterConfig {
        version: version.to_string(),
        ..PdfWriterConfig::default()
    };
    let mut writer = PdfWriter::with_config(config);
    let name = writer.register_embedded_font(EmbeddedFont::from_file(font_path).expect("font"));
    writer
        .add_page(200.0, 200.0)
        .add_embedded_text("ab", 10.0, 10.0, &name, 12.0);
    writer.finish().expect("finish")
}

#[test]
fn test_opentype_label_raises_an_older_header_version() {
    let otf = "tests/fixtures/fonts/StandardSymbolsPS.otf";
    assert!(writer_output(otf, "1.4").starts_with(b"%PDF-1.6\n"));
    assert!(writer_output(otf, "1.7").starts_with(b"%PDF-1.7\n"));
    // A TrueType program needs no such label, so the version is left alone.
    let ttf = "tests/fixtures/fonts/DejaVuSans.ttf";
    assert!(writer_output(ttf, "1.4").starts_with(b"%PDF-1.4\n"));
}
