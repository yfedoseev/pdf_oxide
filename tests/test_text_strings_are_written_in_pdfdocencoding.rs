//! A text string is written in PDFDocEncoding, not Latin-1.
//!
//! ISO 32000-1 §7.9.2.2 writes text strings in PDFDocEncoding or UTF-16BE
//! with a byte-order mark. PDFDocEncoding is not Latin-1 (Annex D.2): byte
//! 0xA0 is the euro sign, 0xAD is undefined, and 0x18–0x1F and 0x80–0x9F hold
//! accents and punctuation. The writer put every character up to U+00FF in
//! as its code-point byte, so a non-breaking space came back as `€`.

use pdf_oxide::writer::{PdfWriter, PdfWriterConfig};
use pdf_oxide::PdfDocument;

fn title_round_trip(title: &str) -> String {
    let config = PdfWriterConfig {
        title: Some(title.to_string()),
        ..PdfWriterConfig::default()
    };
    let mut writer = PdfWriter::with_config(config);
    writer.add_page(612.0, 792.0);
    let doc = PdfDocument::from_bytes(writer.finish().unwrap()).unwrap();
    doc.document_info().unwrap().title.expect("title")
}

#[test]
fn test_characters_where_pdfdocencoding_differs_from_latin_1_survive() {
    for title in [
        "a\u{00A0}b",       // no-break space: 0xA0 is € in PDFDocEncoding
        "soft\u{00AD}hyph", // soft hyphen: 0xAD is undefined in PDFDocEncoding
        "price 5€",         // € is 0xA0 in PDFDocEncoding
        "bullet • here",    // • is 0x80
        "plain café",       // é is the same byte in both
    ] {
        assert_eq!(title_round_trip(title), title);
    }
}
