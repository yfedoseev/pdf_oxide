//! The writer can pack its objects into compressed object streams.
//!
//! ISO 32000-1:2008 §7.5.7: from PDF 1.5 the objects that are not streams
//! can be stored, many to a stream, in object streams that are compressed as
//! one; §7.5.8 gives such a file a cross-reference stream in place of the
//! table. The reader read them and the writer never wrote one, so every save
//! of a document of many small objects was far larger than the same document
//! from the common writers.

use pdf_oxide::geometry::Rect;
use pdf_oxide::object::Object;
use pdf_oxide::writer::{PdfWriter, PdfWriterConfig};
use pdf_oxide::PdfDocument;

/// A page with `links` link annotations, each an object of its own.
fn document(object_streams: bool, version: &str, links: usize) -> PdfWriter {
    let mut writer = PdfWriter::with_config(PdfWriterConfig {
        version: version.to_string(),
        ..Default::default()
    });
    writer.set_object_streams(object_streams);
    {
        let mut page = writer.add_page(612.0, 792.0);
        page.add_text("Packed objects", 72.0, 720.0, "Helvetica", 12.0);
        for n in 0..links {
            let y = 100.0 + n as f32 * 4.0;
            page.link(Rect::new(72.0, y, 100.0, 3.0), format!("https://example.com/{n}"));
        }
        page.finish();
    }
    writer
}

fn contains(haystack: &[u8], needle: &str) -> bool {
    haystack
        .windows(needle.len())
        .any(|w| w == needle.as_bytes())
}

#[test]
fn test_object_streams_are_written_when_asked_for() {
    let bytes = document(true, "1.7", 40).finish().expect("write");
    assert!(contains(&bytes, "/Type /ObjStm") || contains(&bytes, "/Type/ObjStm"));
    assert!(contains(&bytes, "/Type /XRef") || contains(&bytes, "/Type/XRef"));
    assert!(bytes.ends_with(b"%%EOF"));
}

#[test]
fn test_the_classic_layout_is_the_default() {
    let bytes = document(false, "1.7", 40).finish().expect("write");
    assert!(!contains(&bytes, "ObjStm"));
    assert!(contains(&bytes, "\nxref\n"));
}

#[test]
fn test_a_file_with_object_streams_reads_back_whole() {
    let packed = document(true, "1.7", 40).finish().expect("write");
    let classic = document(false, "1.7", 40).finish().expect("write");
    let reread = PdfDocument::from_bytes(packed).expect("parse");
    let original = PdfDocument::from_bytes(classic).expect("parse");
    assert_eq!(reread.page_count().expect("pages"), 1);
    assert_eq!(reread.extract_text(0).expect("text"), original.extract_text(0).expect("text"));
    // Every object the classic file holds resolves to the same value.
    let ids = original.all_object_ids();
    assert!(ids.len() > 40);
    let mut compared = 0;
    for id in ids {
        let at = pdf_oxide::object::ObjectRef::new(id, 0);
        let (Ok(a), Ok(b)) = (original.load_object(at), reread.load_object(at)) else {
            continue;
        };
        // Streams are written in place and carry the same bytes; the rest are
        // read out of the object streams.
        if let (Object::Stream { .. }, Object::Stream { .. }) = (&a, &b) {
            continue;
        }
        assert_eq!(a, b, "object {id}");
        compared += 1;
    }
    assert!(compared > 40, "compared only {compared} objects");
}

#[test]
fn test_object_streams_make_a_document_of_small_objects_smaller() {
    let packed = document(true, "1.7", 200).finish().expect("write");
    let classic = document(false, "1.7", 200).finish().expect("write");
    assert!(
        packed.len() < classic.len() * 9 / 10,
        "packed {} bytes against classic {}",
        packed.len(),
        classic.len()
    );
}

#[test]
fn test_object_streams_need_a_header_version_that_has_them() {
    assert!(document(true, "1.4", 1).finish().is_err());
    assert!(document(true, "1.5", 1).finish().is_ok());
}

#[test]
fn test_the_same_document_is_written_to_the_same_bytes() {
    let first = document(true, "1.7", 40).finish().expect("write");
    let second = document(true, "1.7", 40).finish().expect("write");
    assert_eq!(first, second);
}

#[test]
fn test_the_cross_reference_stream_is_read_without_repair() {
    use pdf_oxide::extractors::warnings::{drain_global_warnings, WarningCategory};
    let bytes = document(true, "1.7", 40).finish().expect("write");
    // startxref names the cross-reference stream itself.
    let text = String::from_utf8_lossy(&bytes).into_owned();
    let at = text.rfind("startxref").expect("startxref") + 10;
    let offset: usize = text[at..]
        .split_whitespace()
        .next()
        .unwrap()
        .parse()
        .unwrap();
    assert!(text[offset..].contains("/Type /XRef") || text[offset..].contains("/Type/XRef"));
    assert!(text[offset..offset + 60].contains(" obj"), "{:?}", &text[offset..offset + 60]);
    let _ = drain_global_warnings();
    let doc = PdfDocument::from_bytes(bytes).expect("parse");
    assert_eq!(doc.page_count().expect("pages"), 1);
    let repaired: Vec<_> = drain_global_warnings()
        .into_iter()
        .filter(|w| w.category == WarningCategory::XrefRecovery)
        .collect();
    assert!(repaired.is_empty(), "the table was rebuilt by scanning: {repaired:?}");
}

#[cfg(feature = "signatures")]
#[test]
fn test_a_file_with_object_streams_can_be_signed_and_the_signature_verifies() {
    use pdf_oxide::signatures::{
        enumerate_signatures, sign_pdf_bytes, verify_all_signatures, DocumentSignatureVerdict,
        SignOptions, SigningCredentials,
    };
    let p12 = std::fs::read("tests/fixtures/test_signing.p12").expect("fixture");
    let credentials = SigningCredentials::from_pkcs12(&p12, "testpass").expect("p12");
    let packed = document(true, "1.7", 40).finish().expect("write");
    let signed = sign_pdf_bytes(&packed, &credentials, SignOptions::default()).expect("sign");
    let doc = PdfDocument::from_bytes(signed).expect("parse");
    assert_eq!(enumerate_signatures(&doc).expect("enumerate").len(), 1);
    assert_eq!(verify_all_signatures(&doc).expect("verify"), DocumentSignatureVerdict::Intact);
}
