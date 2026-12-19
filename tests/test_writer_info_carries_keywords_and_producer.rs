//! The written document information dictionary carries the keywords it was
//! given and names its producer.
//!
//! `PdfWriterConfig::keywords` reached the writer, which built `/Info` from
//! the title, author, subject and creator only, so the keywords were dropped.
//! No `/Producer` was written (ISO 32000-1 Table 317), though the PDF/UA XMP
//! packet did write `pdf:Producer` — so the two metadata stores disagreed.

use pdf_oxide::writer::{PdfWriter, PdfWriterConfig};
use pdf_oxide::PdfDocument;

fn written(config: PdfWriterConfig) -> Vec<u8> {
    let mut writer = PdfWriter::with_config(config);
    writer.add_page(612.0, 792.0);
    writer.finish().expect("build")
}

#[test]
fn test_keywords_and_producer_are_in_the_info_dictionary() {
    let config = PdfWriterConfig {
        keywords: Some("alpha, beta".to_string()),
        ..PdfWriterConfig::default()
    };
    let doc = PdfDocument::from_bytes(written(config)).unwrap();
    let info = doc.document_info().unwrap();
    assert_eq!(info.keywords.as_deref(), Some("alpha, beta"));
    assert!(info.producer.is_some(), "no /Producer");
}

#[test]
fn test_info_and_xmp_name_the_same_producer() {
    let bytes = written(
        PdfWriterConfig::default()
            .tagged_pdf_ua1()
            .with_language("en"),
    );
    let doc = PdfDocument::from_bytes(bytes.clone()).unwrap();
    let producer = doc.document_info().unwrap().producer.expect("no /Producer");
    let text = String::from_utf8_lossy(&bytes);
    assert!(
        text.contains(&format!("<pdf:Producer>{producer}</pdf:Producer>")),
        "XMP pdf:Producer is not the Info /Producer {producer:?}"
    );
}
