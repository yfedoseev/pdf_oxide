//! A Flate stream whose last data byte is a line feed, with `endstream`
//! straight after it and its `/Length` an indirect reference, is read whole
//! and decodes without a partial-recovery report.
//!
//! ISO 32000-1:2008 Table 5: `/Length` counts the bytes from the line after
//! `stream` to the last byte before `endstream`, and it may be an indirect
//! object. A reader that cannot resolve it while parsing and scans for
//! `endstream` instead takes the line feed before the keyword for the end of
//! line §7.3.8.1 asks for, and drops it — but here it is the last byte of the
//! zlib checksum, so the inflater stopped one byte short and the stream was
//! reported as recovered in part.

use flate2::write::ZlibEncoder;
use flate2::Compression;
use pdf_oxide::extractors::warnings::{drain_global_warnings, WarningCategory};
use pdf_oxide::PdfDocument;
use std::io::Write;

/// A content stream and its zlib bytes, chosen so the bytes end in `\n`.
fn content_ending_in_a_line_feed() -> (String, Vec<u8>) {
    for n in 0..100_000 {
        let content = format!(
            "BT /F1 12 Tf 72 700 Td (First line of the page) Tj ET\n\
             BT /F1 12 Tf 72 680 Td (Last line of the page {n}) Tj ET\n"
        );
        let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
        enc.write_all(content.as_bytes()).unwrap();
        let bytes = enc.finish().unwrap();
        if bytes.last() == Some(&b'\n') {
            return (content, bytes);
        }
    }
    unreachable!("one checksum in 256 ends in a line feed");
}

fn page() -> (String, Vec<u8>) {
    let (content, data) = content_ending_in_a_line_feed();
    let mut pdf = b"%PDF-1.4\n".to_vec();
    let mut offsets = Vec::new();
    let mut push = |pdf: &mut Vec<u8>, body: &[u8]| {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", offsets.len()).as_bytes());
        pdf.extend_from_slice(body);
        pdf.extend_from_slice(b"\nendobj\n");
    };
    push(&mut pdf, b"<< /Type /Catalog /Pages 2 0 R >>");
    push(&mut pdf, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    push(
        &mut pdf,
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
          /Resources << /Font << /F1 << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> >> >> >>",
    );
    // No end of line between the data and the keyword.
    let mut stream = b"<</Length 5 0 R/Filter /FlateDecode>>\nstream\n".to_vec();
    stream.extend_from_slice(&data);
    stream.extend_from_slice(b"endstream");
    push(&mut pdf, &stream);
    push(&mut pdf, data.len().to_string().as_bytes());
    let xref = pdf.len();
    let n = offsets.len() + 1;
    pdf.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    (content, pdf)
}

#[test]
fn test_a_stream_ending_in_a_line_feed_is_read_whole_and_not_reported() {
    let (content, pdf) = page();
    let last_line = content.lines().last().unwrap();
    let last_words = &last_line[last_line.find('(').unwrap() + 1..last_line.find(')').unwrap()];
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let _ = drain_global_warnings();
    let text = doc.extract_text(0).unwrap();
    assert!(text.contains("First line of the page"), "{text:?}");
    assert!(text.contains(last_words), "the stream's end was lost: {text:?}");
    let partial: Vec<_> = doc
        .structured_warnings()
        .into_iter()
        .chain(drain_global_warnings())
        .filter(|w| w.category == WarningCategory::ContentSkipped && w.message.contains("Flate"))
        .collect();
    assert!(partial.is_empty(), "a whole stream was reported as partial: {partial:?}");
}
