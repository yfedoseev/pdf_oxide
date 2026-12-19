//! The PDF/UA identification names no amendment that does not exist.
//!
//! ISO 14289-1:2014 has no amendment, and `pdfuaid:amd` is present only to
//! name one. The PDF/UA XMP packet wrote `<pdfuaid:amd>2005</pdfuaid:amd>` in
//! every tagged document, a year borrowed from the PDF/A identification.

use pdf_oxide::writer::{PdfWriter, PdfWriterConfig};

#[test]
fn test_tagged_document_identifies_pdfua_part_1_without_an_amendment() {
    let config = PdfWriterConfig::default()
        .tagged_pdf_ua1()
        .with_language("en-US");
    let mut writer = PdfWriter::with_config(config);
    writer.add_page(612.0, 792.0);
    let bytes = writer.finish().expect("build");
    let text = String::from_utf8_lossy(&bytes);
    assert!(text.contains("<pdfuaid:part>1</pdfuaid:part>"), "no PDF/UA identification");
    assert!(!text.contains("pdfuaid:amd"), "a PDF/UA amendment is named");
}
