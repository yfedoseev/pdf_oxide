//! A FlateDecode stream read only by a recovery strategy is reported.
//!
//! ISO 32000-1:2008 §7.4.4 defers to RFC 1950, whose header names deflate as
//! compression method 8. A stream whose header names another method, or that
//! has no zlib wrapper at all, was read by skipping or rewriting the header or
//! as raw deflate, and came back as an ordinary success. Reading it is fine;
//! the reading is now in `structured_warnings()`.

mod common;

use common::{obj, write_xref};
use flate2::write::ZlibEncoder;
use flate2::Compression;
use pdf_oxide::extractors::warnings::WarningCategory;
use pdf_oxide::PdfDocument;
use std::io::Write;

const CONTENT: &str = "BT /F1 18 Tf 72 700 Td (Recovered sentence) Tj ET";

/// One page whose content stream is `encoded`, labelled `/FlateDecode`.
fn page(encoded: &[u8]) -> Vec<u8> {
    let mut buf = b"%PDF-1.7\n".to_vec();
    let mut off = vec![0usize; 6];
    obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
         /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>",
    );
    off[4] = buf.len();
    buf.extend_from_slice(
        format!("4 0 obj\n<< /Length {} /Filter /FlateDecode >>\nstream\n", encoded.len())
            .as_bytes(),
    );
    buf.extend_from_slice(encoded);
    buf.extend_from_slice(b"\nendstream\nendobj\n");
    obj(
        &mut buf,
        &mut off,
        5,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
    );
    write_xref(&mut buf, &off);
    buf
}

fn zlib(data: &[u8]) -> Vec<u8> {
    let mut encoder = ZlibEncoder::new(Vec::new(), Compression::default());
    encoder.write_all(data).unwrap();
    encoder.finish().unwrap()
}

/// The page's text and the recovery reports raised while reading it.
fn read(pdf: Vec<u8>) -> (String, Vec<String>) {
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let text = doc.extract_text(0).unwrap();
    let reports = doc
        .structured_warnings()
        .into_iter()
        .filter(|w| {
            w.category == WarningCategory::SpecViolation
                && w.message
                    .contains("FlateDecode stream read through a recovery")
        })
        .map(|w| w.message)
        .collect();
    (text, reports)
}

#[test]
fn test_a_flate_stream_with_a_wrong_compression_method_is_reported() {
    let mut encoded = zlib(CONTENT.as_bytes());
    encoded[0] = 0x79; // compression method 9
    let (text, reports) = read(page(&encoded));
    assert!(text.contains("Recovered sentence"), "{text:?}");
    assert!(
        !reports.is_empty(),
        "a stream whose zlib header names method 9 was read with no report"
    );
}

#[test]
fn test_a_raw_deflate_stream_labelled_flate_is_reported() {
    // One stored, final deflate block (RFC 1951 §3.2.4), with no zlib header.
    let len = CONTENT.len() as u16;
    let mut raw = vec![0x01];
    raw.extend_from_slice(&len.to_le_bytes());
    raw.extend_from_slice(&(!len).to_le_bytes());
    raw.extend_from_slice(CONTENT.as_bytes());
    let (text, reports) = read(page(&raw));
    assert!(text.contains("Recovered sentence"), "{text:?}");
    assert!(!reports.is_empty(), "a stream with no zlib wrapper was read with no report");
}

/// **The control.** A whole zlib stream reads with no recovery report.
#[test]
fn test_a_whole_flate_stream_is_not_reported() {
    let (text, reports) = read(page(&zlib(CONTENT.as_bytes())));
    assert!(text.contains("Recovered sentence"), "{text:?}");
    assert!(reports.is_empty(), "{reports:?}");
}
