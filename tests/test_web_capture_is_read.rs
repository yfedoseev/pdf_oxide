//! A web-captured document's capture information is read.
//!
//! ISO 32000-1 §14.10: a document built by capturing web pages carries
//! `/SpiderInfo` in its catalog and `/URLS` / `/IDS` name trees mapping each
//! source URL or digital identifier to a content set: the pages (or images)
//! one capture produced, with the URL they came from. None of it was read.

mod common;

use pdf_oxide::web_capture::ContentSetKind;
use pdf_oxide::PdfDocument;

fn pdf(spider: bool) -> Vec<u8> {
    let mut buf = b"%PDF-1.7\n".to_vec();
    let mut off = vec![0usize; 6];
    let catalog = if spider {
        "<< /Type /Catalog /Pages 2 0 R /SpiderInfo << /V 1.0 >> \
         /Names << /URLS << /Names [(http://example.com/) 5 0 R] >> >> >>"
    } else {
        "<< /Type /Catalog /Pages 2 0 R >>"
    };
    common::obj(&mut buf, &mut off, 1, catalog);
    common::obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    common::obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R >>",
    );
    common::stream(&mut buf, &mut off, 4, b"");
    common::obj(
        &mut buf,
        &mut off,
        5,
        "<< /Type /SpiderContentSet /S /SPS /ID <0102A0FF> /O [3 0 R] \
         /SI << /AU (http://example.com/) /TS (D:20200101120000Z) >> >>",
    );
    common::write_xref(&mut buf, &off);
    buf
}

#[test]
fn test_a_web_captured_documents_content_sets_are_read() {
    let doc = PdfDocument::from_bytes(pdf(true)).unwrap();
    let capture = doc.web_capture().unwrap().expect("web capture");
    assert_eq!(capture.version, Some(1.0));
    assert_eq!(capture.content_sets.len(), 1);
    let set = &capture.content_sets[0];
    assert_eq!(set.kind, ContentSetKind::Pages);
    assert_eq!(set.id, vec![0x01, 0x02, 0xA0, 0xFF]);
    assert_eq!(set.urls, vec!["http://example.com/".to_string()]);
    assert_eq!(set.pages, vec![0]);
}

/// **The control.** A document that is not a web capture has none.
#[test]
fn test_a_document_without_spider_info_has_no_web_capture() {
    let doc = PdfDocument::from_bytes(pdf(false)).unwrap();
    assert!(doc.web_capture().unwrap().is_none());
}
