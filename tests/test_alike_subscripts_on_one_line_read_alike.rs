//! Two subscript digits of one shape on one line read alike, though the
//! second base run opens with a space drawn at the script's level (the run
//! reports that lowered baseline): the digit is then measured against the
//! line's baseline. One read lowered and the other plain.
//! Invented text.

use pdf_oxide::PdfDocument;

fn page() -> Vec<u8> {
    let content: &[u8] = b"BT /F1 9.96 Tf 1 0 0 1 72 700 Tm (The pair) Tj ET\n\
    BT /F2 9.96 Tf 1 0 0 1 117 700 Tm (x) Tj ET\n\
    BT /F1 6.97 Tf 1 0 0 1 121.4 698.45 Tm (1) Tj ET\n\
    BT /F2 9.96 Tf 1 0 0 1 125.5 698.45 Tm ( y) Tj ET\n\
    BT /F1 6.97 Tf 1 0 0 1 134.4 698.45 Tm (1) Tj ET\n\
    BT /F1 9.96 Tf 1 0 0 1 145 700 Tm (holds the first row of the grid.) Tj ET\n\
    BT /F1 9.5 Tf 1 0 0 1 72 686.0 Tm (the quiet river bends past the old mill where light falls on the stones) Tj ET\n\
    BT /F1 9.5 Tf 1 0 0 1 72 674.6 Tm (the quiet river bends past the old mill where light falls on the stones) Tj ET\n\
    BT /F1 9.5 Tf 1 0 0 1 72 663.2 Tm (the quiet river bends past the old mill where light falls on the stones) Tj ET\n\
    ";
    let mut buf: Vec<u8> = Vec::new();
    let mut off = vec![0usize; 7];
    let obj = |buf: &mut Vec<u8>, off: &mut Vec<usize>, id: usize, body: &str| {
        off[id] = buf.len();
        buf.extend_from_slice(format!("{id} 0 obj\n{body}\nendobj\n").as_bytes());
    };
    buf.extend_from_slice(b"%PDF-1.7\n");
    obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
         /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> /Contents 4 0 R >>",
    );
    off[4] = buf.len();
    buf.extend_from_slice(format!("4 0 obj\n<< /Length {} >>\nstream\n", content.len()).as_bytes());
    buf.extend_from_slice(content);
    buf.extend_from_slice(b"\nendstream\nendobj\n");
    obj(
        &mut buf,
        &mut off,
        5,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Times-Roman /Encoding /WinAnsiEncoding >>",
    );
    obj(
        &mut buf,
        &mut off,
        6,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Times-Italic /Encoding /WinAnsiEncoding >>",
    );
    let xref = buf.len();
    buf.extend_from_slice(b"xref\n0 7\n0000000000 65535 f \n");
    for o in &off[1..] {
        buf.extend_from_slice(format!("{o:010} 00000 n \n").as_bytes());
    }
    buf.extend_from_slice(
        format!("trailer\n<< /Size 7 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    buf
}

#[test]
fn test_alike_subscripts_on_one_line_read_alike() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let text = doc.extract_text(0).expect("text");
    let line = text.lines().find(|l| l.contains("The pair")).unwrap_or("");
    let lowered = line.matches('\u{2081}').count();
    assert_eq!(lowered, 2, "the two alike subscripts read lowered alike: {line:?}");
}
