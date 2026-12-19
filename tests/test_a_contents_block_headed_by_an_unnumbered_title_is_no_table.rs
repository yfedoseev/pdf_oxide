//! A block of a contents list set as plain text, no rule drawn: a section
//! title indented under no number, then numbered entries. Its first line's
//! empty number column reads as a title, not as the empty stub of a table's
//! header row, so the block is no table. (A stub head is drawn: the rules
//! close its cell; ISO 32000-1:2008 §14.8.4.3.4.)

use pdf_oxide::document::PdfDocument;

fn page() -> Vec<u8> {
    let top = 842.0f32;
    let mut content = String::from("BT /F1 10 Tf\n");
    for (x, y, t) in [
        (150.8, 560.0, "Lumen Records"),
        (126.5, 573.6, "4.3.1"),
        (150.8, 573.6, "Quotelets"),
        (126.5, 587.2, "4.3.2"),
        (150.8, 587.2, "Example: Vellum Derivation"),
    ] {
        content.push_str(&format!("1 0 0 1 {x} {} Tm ({t}) Tj\n", top - y));
    }
    content.push_str("ET");
    pdf(content.as_bytes())
}

fn pdf(content: &[u8]) -> Vec<u8> {
    let mut out = b"%PDF-1.4\n".to_vec();
    let mut offsets = vec![0usize];
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>".to_vec(),
        [format!("<< /Length {} >>\nstream\n", content.len()).as_bytes(), content, b"\nendstream"].concat(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>".to_vec(),
    ];
    for (n, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", n + 1).as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
    }
    let xref = out.len();
    out.extend_from_slice(format!("xref\n0 {}\n0000000000 65535 f\r\n", offsets.len()).as_bytes());
    for off in &offsets[1..] {
        out.extend_from_slice(format!("{off:010} 00000 n\r\n").as_bytes());
    }
    out.extend_from_slice(
        format!("trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n", offsets.len())
            .as_bytes(),
    );
    out
}

#[test]
fn test_a_contents_block_headed_by_an_unnumbered_title_is_no_table() {
    let doc = PdfDocument::from_bytes(page()).expect("parse");
    let tables = doc.extract_tables(0).unwrap();
    assert!(tables.is_empty(), "no table: {tables:?}");
}
