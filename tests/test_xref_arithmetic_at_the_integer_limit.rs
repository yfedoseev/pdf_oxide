//! Cross-reference arithmetic on values at the top of the integer range does
//! not overflow.
//!
//! Two sums were unchecked, and each panics wherever overflow is checked:
//!
//! - reading a cross-reference stream estimates the bytes it needs from its
//!   `/Length` plus the bytes around it, and a `/Length` of the largest
//!   integer overflowed the estimate;
//! - a file with bytes before its `%PDF` header has its offsets shifted by
//!   that many bytes, and an entry whose offset is the largest integer
//!   overflowed the shift.
//!
//! Both now saturate: the value is wrong, and is treated as a wrong value is.

use pdf_oxide::PdfDocument;

#[test]
fn test_an_xref_stream_length_of_the_largest_integer_is_read() {
    let content = "BT /F1 12 Tf 72 700 Td (MARK) Tj ET";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    for (i, body) in objects.iter().enumerate() {
        pdf.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    pdf.extend_from_slice(
        b"6 0 obj\n<< /Type /XRef /Size 7 /W [1 4 2] /Root 1 0 R \
          /Length 18446744073709551615 >>\nstream\n\x00\x00\x00\x00\x00\xff\xff\nendstream\nendobj\n",
    );
    pdf.extend_from_slice(format!("startxref\n{xref}\n%%EOF\n").as_bytes());

    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("huge_xref_length.pdf");
    std::fs::write(&path, &pdf).expect("write");
    let doc = PdfDocument::open(&path).expect("open");
    assert!(doc.extract_text(0).expect("extract").contains("MARK"));
}

#[test]
fn test_an_offset_of_the_largest_integer_is_shifted_past_a_header_prefix() {
    // Offsets are written from `%PDF`; five bytes precede it, so every
    // offset is shifted by five, and object 6's offset is the largest there is.
    let prefix = b"JUNK\n";
    let content = "BT /F1 12 Tf 72 700 Td (MARK) Tj ET";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
    ];
    let mut body = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, text) in objects.iter().enumerate() {
        offsets.push(body.len() as u64);
        body.extend_from_slice(format!("{} 0 obj\n{text}\nendobj\n", i + 1).as_bytes());
    }
    let xref = body.len() as u64;
    let mut rows = Vec::new();
    let mut row = |t: u8, f2: u64, f3: u16| {
        rows.push(t);
        rows.extend_from_slice(&f2.to_be_bytes());
        rows.extend_from_slice(&f3.to_be_bytes());
    };
    row(0, 0, 65535);
    for off in &offsets {
        row(1, *off, 0);
    }
    row(1, u64::MAX, 0);
    row(1, xref, 0);
    body.extend_from_slice(
        format!(
            "7 0 obj\n<< /Type /XRef /Size 8 /W [1 8 2] /Root 1 0 R /Length {} >>\nstream\n",
            rows.len()
        )
        .as_bytes(),
    );
    body.extend_from_slice(&rows);
    body.extend_from_slice(format!("\nendstream\nendobj\nstartxref\n{xref}\n%%EOF\n").as_bytes());
    let pdf = [prefix.to_vec(), body].concat();

    let doc = PdfDocument::from_bytes(pdf).expect("open");
    assert!(doc.extract_text(0).expect("extract").contains("MARK"));
}
