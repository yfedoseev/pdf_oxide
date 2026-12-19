//! A cross-reference stream with a PNG predictor whose entries end inside
//! its last row: the producer wrote that row short, stopping at the last
//! entry's last byte. Every row still opens with a valid row tag (ISO
//! 32000-1:2008 §7.4.4.4), so the stream is read as written, and the objects
//! it places, one of them kept in an object stream (§7.5.7), are found.
//! An older copy of that object, left written in the body, is not the one
//! the cross-reference places (§7.5.6): a reader that set the stream aside
//! and scanned the body would take it.

use std::io::Write as _;

use pdf_oxide::PdfDocument;

/// Entries of `/W [1 2 1]`, cut into PNG-Up rows of `columns` bytes, the
/// last row short, and Flate-compressed.
fn rows(entries: &[(u8, u16, u8)], columns: usize) -> Vec<u8> {
    let mut raw = Vec::new();
    for &(t, f2, f3) in entries {
        raw.push(t);
        raw.extend(f2.to_be_bytes());
        raw.push(f3);
    }
    let mut out = Vec::new();
    let mut prev = vec![0u8; columns];
    for row in raw.chunks(columns) {
        out.push(2);
        for (k, b) in row.iter().enumerate() {
            out.push(b.wrapping_sub(prev[k]));
            prev[k] = *b;
        }
    }
    let mut z = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
    z.write_all(&out).unwrap();
    z.finish().unwrap()
}

/// Writes object `n` and records where it starts.
fn put(buf: &mut Vec<u8>, off: &mut [usize; 8], n: usize, body: &[u8]) {
    off[n] = buf.len();
    buf.extend_from_slice(format!("{n} 0 obj\n").as_bytes());
    buf.extend_from_slice(body);
    buf.extend_from_slice(b"\nendobj\n");
}

fn pdf() -> Vec<u8> {
    let mut buf = b"%PDF-1.5\n".to_vec();
    let mut off = [0usize; 8];
    put(&mut buf, &mut off, 1, b"<< /Type /Catalog /Pages 2 0 R >>");
    put(&mut buf, &mut off, 2, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    put(
        &mut buf,
        &mut off,
        3,
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
          /Resources << /Font << /F1 6 0 R >> >> /Contents 4 0 R >>",
    );
    let content = b"BT /F1 12 Tf 72 700 Td (A line kept in its objects) Tj ET";
    let mut s4 = format!("<< /Length {} >>\nstream\n", content.len()).into_bytes();
    s4.extend_from_slice(content);
    s4.extend_from_slice(b"\nendstream");
    put(&mut buf, &mut off, 4, &s4);
    // An older copy of object 6, left in the body; the cross-reference
    // places object 6 in the object stream.
    put(&mut buf, &mut off, 6, b"<< /Type /Font /Subtype /Type1 /BaseFont /Courier >>");
    // Object 6, the font, kept in object stream 5.
    let font = b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>";
    let head = b"6 0 ";
    let mut objstm = format!(
        "<< /Type /ObjStm /N 1 /First {} /Length {} >>\nstream\n",
        head.len(),
        head.len() + font.len()
    )
    .into_bytes();
    objstm.extend_from_slice(head);
    objstm.extend_from_slice(font);
    objstm.extend_from_slice(b"\nendstream");
    put(&mut buf, &mut off, 5, &objstm);
    let xref_at = buf.len();
    let entries = [
        (0u8, 0u16, 255u8),
        (1, off[1] as u16, 0),
        (1, off[2] as u16, 0),
        (1, off[3] as u16, 0),
        (1, off[4] as u16, 0),
        (1, off[5] as u16, 0),
        (2, 5, 0),
        (1, xref_at as u16, 0),
    ];
    // 32 entry bytes in rows of 5: six full rows and a short one of 2.
    let data = rows(&entries, 5);
    let mut s7 = format!(
        "<< /Type /XRef /Size 8 /W [1 2 1] /Root 1 0 R /Filter /FlateDecode \
         /DecodeParms << /Columns 5 /Predictor 12 >> /Length {} >>\nstream\n",
        data.len()
    )
    .into_bytes();
    s7.extend_from_slice(&data);
    s7.extend_from_slice(b"\nendstream");
    put(&mut buf, &mut off, 7, &s7);
    buf.extend_from_slice(format!("startxref\n{xref_at}\n%%EOF\n").as_bytes());
    buf
}

#[test]
fn test_an_xref_stream_ending_in_a_short_row_opens_its_objects() {
    let doc = PdfDocument::from_bytes(pdf()).expect("open");
    let text = doc.extract_text(0).expect("text");
    assert!(text.contains("A line kept in its objects"), "{text:?}");
    let spans = doc.extract_spans(0).expect("spans");
    assert!(!spans.is_empty(), "the line's spans");
    assert!(
        spans.iter().all(|s| s.font_name.contains("Helvetica")),
        "the font the cross-reference places in the object stream: {:?}",
        spans
            .iter()
            .map(|s| s.font_name.clone())
            .collect::<Vec<_>>()
    );
}
