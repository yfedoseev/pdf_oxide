//! Two titles set one under the other at their own leading, in one size and
//! weight, each a question filling most of the measure, are two headings: a
//! line that closes a question closes its heading. Joined, the pair read as
//! two sentences and lost its heading. Invented text.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

fn page() -> Vec<u8> {
    let content: &[u8] = b"BT /F2 20 Tf 1 0 0 1 72 700 Tm (What are the gates of the old harbour for?) Tj ET\n\
    BT /F2 20 Tf 1 0 0 1 72 676 Tm (What are the rings on the mooring wall for?) Tj ET\n\
    BT /F1 9.5 Tf 1 0 0 1 72 640.0 Tm (the quiet river bends past the old mill where light falls on the stones) Tj ET\n\
    BT /F1 9.5 Tf 1 0 0 1 72 628.6 Tm (the quiet river bends past the old mill where light falls on the stones) Tj ET\n\
    BT /F1 9.5 Tf 1 0 0 1 72 617.2 Tm (the quiet river bends past the old mill where light falls on the stones) Tj ET\n\
    BT /F1 9.5 Tf 1 0 0 1 72 605.8 Tm (the quiet river bends past the old mill where light falls on the stones) Tj ET\n\
    BT /F1 9.5 Tf 1 0 0 1 72 594.4 Tm (the quiet river bends past the old mill where light falls on the stones) Tj ET\n\
    BT /F1 9.5 Tf 1 0 0 1 72 583.0 Tm (the quiet river bends past the old mill where light falls on the stones) Tj ET\n\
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
fn test_two_stacked_titles_each_ending_a_question_are_two_headings() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let md = doc
        .to_markdown(0, &ConversionOptions::default())
        .expect("markdown");
    for title in ["gates of the old harbour", "rings on the mooring wall"] {
        assert!(
            md.lines()
                .any(|l| l.starts_with('#') && l.contains(title) && !l.contains("for? What")),
            "{title:?} is a heading of its own: {md}"
        );
    }
}
