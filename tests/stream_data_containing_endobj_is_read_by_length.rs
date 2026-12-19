//! A stream whose data contains the bytes `endobj` is read whole, by its
//! `/Length`.
//!
//! ISO 32000-1:2008 §7.3.8.1 and Table 5: a stream's data is the `/Length`
//! bytes after the `stream` keyword, whatever bytes they are. The object
//! loader cut an object at the first `endobj` it met, so a stream holding
//! those bytes lost its tail and the whole object read as null.

use pdf_oxide::PdfDocument;

/// A one-page file whose content stream is `content`; `indirect_length`
/// stores `/Length` as an indirect object.
fn page(content: &[u8], indirect_length: bool) -> Vec<u8> {
    let length = if indirect_length {
        "6 0 R".to_string()
    } else {
        content.len().to_string()
    };
    let mut stream = format!("<< /Length {length} >>\nstream\n").into_bytes();
    stream.extend_from_slice(content);
    stream.extend_from_slice(b"\nendstream");
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
          /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_vec(),
        stream,
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec(),
        content.len().to_string().into_bytes(),
    ];
    let mut out = b"%PDF-1.4\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
    }
    let xref = out.len();
    let n = objects.len() + 1;
    out.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    out
}

const CONTENT: &[u8] = b"BT /F1 24 Tf 72 700 Td (first endobj line) Tj ET\n\
    BT /F1 24 Tf 72 650 Td (second line) Tj ET";

#[test]
fn test_stream_data_containing_endobj_is_read_whole() {
    let text = PdfDocument::from_bytes(page(CONTENT, false))
        .unwrap()
        .extract_text(0)
        .unwrap();
    assert!(text.contains("first endobj line"), "{text:?}");
    assert!(text.contains("second line"), "{text:?}");
}

#[test]
fn test_stream_with_indirect_length_containing_endobj_is_read_whole() {
    let text = PdfDocument::from_bytes(page(CONTENT, true))
        .unwrap()
        .extract_text(0)
        .unwrap();
    assert!(text.contains("first endobj line"), "{text:?}");
    assert!(text.contains("second line"), "{text:?}");
}

#[test]
fn test_stream_data_containing_endstream_endobj_is_read_by_length() {
    // The data itself holds an `endstream`/`endobj` pair on its own lines;
    // only /Length says where the data ends.
    let content = b"BT /F1 24 Tf 72 700 Td (before) Tj ET\n% endstream\n% endobj\n\
        BT /F1 24 Tf 72 650 Td (after) Tj ET";
    let text = PdfDocument::from_bytes(page(content, false))
        .unwrap()
        .extract_text(0)
        .unwrap();
    assert!(text.contains("before") && text.contains("after"), "{text:?}");
}

/// A one-page file whose content stream declares `/Length declared`, which
/// is not the length of its data.
fn page_with_wrong_length(content: &[u8], declared: usize) -> Vec<u8> {
    let mut stream = format!("<< /Length {declared} >>\nstream\n").into_bytes();
    stream.extend_from_slice(content);
    stream.extend_from_slice(b"\nendstream");
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
          /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_vec(),
        stream,
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec(),
    ];
    let mut out = b"%PDF-1.4\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
    }
    let xref = out.len();
    let n = objects.len() + 1;
    out.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    out
}

#[test]
fn test_stream_whose_length_runs_past_endstream_is_read_to_endstream() {
    // /Length names more bytes than the data holds; the bytes after it are
    // the next objects, not `endstream`, so the length is not trusted.
    let content = b"BT /F1 24 Tf 72 700 Td (Overlong length) Tj ET";
    let text = PdfDocument::from_bytes(page_with_wrong_length(content, content.len() + 40))
        .unwrap()
        .extract_text(0)
        .unwrap();
    assert!(text.contains("Overlong length"), "{text:?}");
}

#[test]
fn test_stream_whose_length_stops_short_is_read_to_endstream() {
    let content = b"BT /F1 24 Tf 72 700 Td (Short length) Tj ET";
    let text = PdfDocument::from_bytes(page_with_wrong_length(content, 10))
        .unwrap()
        .extract_text(0)
        .unwrap();
    assert!(text.contains("Short length"), "{text:?}");
}
