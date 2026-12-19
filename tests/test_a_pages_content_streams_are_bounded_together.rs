//! A page's content streams are bounded together, not only one by one.
//!
//! `/Contents` may be an array of streams (ISO 32000-1:2008 §7.7.3.3, Table
//! 30), and the page's instructions are their concatenation. Each stream was
//! decoded under the decompression limit, and the pieces were concatenated
//! with no limit on the whole: an array that names one stream just under the
//! limit forty times asked for forty times the limit, from a file of a few
//! kilobytes, and no single stream tripped anything.
//!
//! The concatenation is now held to the same limit as one stream. A page that
//! passes it keeps the instructions read so far and reports the rest as
//! missing. The fixture is one Flate stream of 100 MB of spaces — content an
//! interpreter reads as nothing — named three times.

use std::io::Write;

use pdf_oxide::PdfDocument;

fn page_naming(stream_count: usize, stream_bytes: usize) -> Vec<u8> {
    let mut enc = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::fast());
    let chunk = vec![b' '; 1 << 20];
    for _ in 0..stream_bytes >> 20 {
        enc.write_all(&chunk).unwrap();
    }
    let compressed = enc.finish().unwrap();
    let refs = vec!["4 0 R"; stream_count].join(" ");
    let mut objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        format!("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents [{refs}] >>")
            .into_bytes(),
    ];
    let mut stream =
        format!("<< /Filter /FlateDecode /Length {} >>\nstream\n", compressed.len()).into_bytes();
    stream.extend_from_slice(&compressed);
    stream.extend_from_slice(b"\nendstream");
    objects.push(stream);

    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        pdf.extend_from_slice(body);
        pdf.extend_from_slice(b"\nendobj\n");
    }
    let xref = pdf.len();
    let n = objects.len() + 1;
    pdf.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

fn content_warnings(doc: &PdfDocument) -> Vec<String> {
    doc.structured_warnings()
        .into_iter()
        .filter(|w| w.message.contains("/Contents"))
        .map(|w| w.message)
        .collect()
}

#[test]
fn test_content_streams_past_the_limit_together_are_reported() {
    let doc = PdfDocument::from_bytes(page_naming(3, 100 << 20)).expect("fixture parses");
    let _ = doc.extract_text(0);
    let warnings = content_warnings(&doc);
    assert!(
        warnings.iter().any(|w| w.contains("limit")),
        "300 MB of content in three streams must be stopped and reported: {warnings:?}"
    );
}

/// **The control.** The same stream named once is under the limit and reads
/// without a warning.
#[test]
fn test_content_streams_under_the_limit_are_read_whole() {
    let doc = PdfDocument::from_bytes(page_naming(1, 100 << 20)).expect("fixture parses");
    let _ = doc.extract_text(0);
    assert!(content_warnings(&doc).is_empty(), "{:?}", content_warnings(&doc));
}
