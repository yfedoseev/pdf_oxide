//! A heading drawn in two runs a quarter over a large body (15 pt over 12 pt),
//! the second opening with the apostrophe of the first word, stays a heading:
//! its second run on the baseline is the heading's own, not text after a
//! run-in label, as no line in its size goes on under it.
//! Invented text.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

fn page() -> Vec<u8> {
    let content: &[u8] = b"BT /F2 18 Tf 1 0 0 1 72 740 Tm (Harbour Ledger Notes) Tj ET\n\
    BT /F2 15 Tf 1 0 0 1 72 700 Tm (What) Tj ET\n\
    BT /F2 15 Tf 1 0 0 1 111.6 700 Tm (\\222s new in this release) Tj ET\n\
    BT /F1 12 Tf 1 0 0 1 72 676 Tm (The ledger now keeps the tides of the outer basin by the hour.) Tj ET\n\
    BT /F1 12 Tf 1 0 0 1 72 661.6 Tm (Each page holds a week and the notes of the harbour master.) Tj ET\n\
    BT /F1 12 Tf 1 0 0 1 72 647.2 Tm (The gates are listed with the hours they stand open each day.) Tj ET\n\
    BT /F2 14 Tf 1 0 0 1 72 612 Tm (Tide tables) Tj ET\n\
    BT /F1 12 Tf 1 0 0 1 72 590 Tm (The tables run from the first of the month to its last day.) Tj ET\n";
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
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
    );
    obj(
        &mut buf,
        &mut off,
        6,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>",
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
fn test_a_heading_in_two_runs_a_quarter_over_the_body_stays_a_heading() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let options = ConversionOptions::default();
    let md = doc.to_markdown(0, &options).expect("markdown");
    assert!(
        md.lines()
            .any(|l| l.starts_with('#') && l.contains("new in this release")),
        "the heading stays a heading: {md}"
    );
    let html = doc.to_html(0, &options).expect("html");
    assert!(
        html.lines()
            .any(|l| l.contains("<h") && l.contains("new in this release")),
        "the heading stays a heading in html: {html}"
    );
}
