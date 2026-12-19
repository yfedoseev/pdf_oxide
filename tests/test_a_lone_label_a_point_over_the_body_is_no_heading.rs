//! A label set alone, a point and a half over the body (a figure's label, a
//! form's value, a running head), is no heading: a heading steps two and a
//! half points or more over its body. Invented text.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

fn page() -> Vec<u8> {
    let content: &[u8] = b"BT /F1 9.5 Tf 1 0 0 1 72 720.0 Tm (the quiet river bends past the old mill where light falls on the stones) Tj ET\n\
    BT /F1 9.5 Tf 1 0 0 1 72 708.6 Tm (the quiet river bends past the old mill where light falls on the stones) Tj ET\n\
    BT /F1 9.5 Tf 1 0 0 1 72 697.2 Tm (the quiet river bends past the old mill where light falls on the stones) Tj ET\n\
    BT /F1 9.5 Tf 1 0 0 1 72 685.8 Tm (the quiet river bends past the old mill where light falls on the stones) Tj ET\n\
    BT /F1 11 Tf 1 0 0 1 200 640 Tm (Mooring ring controller) Tj ET\n\
    BT /F1 9.5 Tf 1 0 0 1 72 600.0 Tm (the quiet river bends past the old mill where light falls on the stones) Tj ET\n\
    BT /F1 9.5 Tf 1 0 0 1 72 588.6 Tm (the quiet river bends past the old mill where light falls on the stones) Tj ET\n\
    BT /F1 9.5 Tf 1 0 0 1 72 577.2 Tm (the quiet river bends past the old mill where light falls on the stones) Tj ET\n\
    BT /F1 9.5 Tf 1 0 0 1 72 565.8 Tm (the quiet river bends past the old mill where light falls on the stones) Tj ET\n\
    ";
    let mut buf: Vec<u8> = Vec::new();
    let mut off = vec![0usize; 6];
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
         /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>",
    );
    off[4] = buf.len();
    buf.extend_from_slice(format!("4 0 obj\n<< /Length {} >>\nstream\n", content.len()).as_bytes());
    buf.extend_from_slice(content);
    buf.extend_from_slice(b"\nendstream\nendobj\n");
    obj(
        &mut buf,
        &mut off,
        5,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
    );
    let xref = buf.len();
    buf.extend_from_slice(b"xref\n0 6\n0000000000 65535 f \n");
    for o in &off[1..] {
        buf.extend_from_slice(format!("{o:010} 00000 n \n").as_bytes());
    }
    buf.extend_from_slice(
        format!("trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    buf
}

#[test]
fn test_a_lone_label_a_point_over_the_body_is_no_heading() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let options = ConversionOptions::default();
    let md = doc.to_markdown(0, &options).expect("markdown");
    assert!(
        !md.lines()
            .any(|l| l.starts_with('#') && l.contains("Mooring ring")),
        "{md}"
    );
    let html = doc.to_html(0, &options).expect("html");
    assert!(
        !html
            .lines()
            .any(|l| l.contains("<h") && l.contains("Mooring ring")),
        "{html}"
    );
}
