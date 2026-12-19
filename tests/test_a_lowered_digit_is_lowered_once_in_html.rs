//! A digit drawn small and lowered beside its base (a chemical formula's
//! count) is lowered once in HTML: the `<sub>` holds the plain digit, not a
//! subscript character the text writes for it, which would read lowered
//! twice. Invented text.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

fn page() -> Vec<u8> {
    let content = b"BT /F1 10 Tf 1 0 0 1 72 700 Tm (The sample held) Tj ET\n\
        BT /F1 10 Tf 1 0 0 1 145 700 Tm (H) Tj ET\n\
        BT /F1 7 Tf 1 0 0 1 152.2 697.6 Tm (2) Tj ET\n\
        BT /F1 10 Tf 1 0 0 1 156.1 700 Tm (O and salt.) Tj ET\n\
        BT /F1 10 Tf 1 0 0 1 72 686 Tm (A second line of the body follows the first one here.) Tj ET\n";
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
fn test_a_lowered_digit_is_lowered_once_in_html() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let html = doc.to_html(0, &ConversionOptions::default()).expect("html");
    assert!(!html.contains("<sub>\u{2082}"), "lowered twice: {html}");
    let text = doc.extract_text(0).expect("text");
    assert!(
        html.contains("<sub>2</sub>") || !text.contains('\u{2082}'),
        "the count is a subscript in html when the text lowers it: {html} / {text}"
    );
}
