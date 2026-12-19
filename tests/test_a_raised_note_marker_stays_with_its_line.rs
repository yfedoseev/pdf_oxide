//! Notes under a table, each opened by a small marker raised so that its top
//! touches the line above: each marker is read with its own note, not before
//! the last line of the note above it.

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::PdfDocument;

const CONTENT: &[u8] = b"BT /F1 10 Tf 72 700 Td 13 TL \
(A paragraph of body text opens the page and runs on for a few lines) Tj T* \
(so that the page has a body size of its own, and a table follows it.) Tj T* \
(The table is not drawn here; only the notes under it are set below.) Tj ET \
BT /F1 6.97 Tf 1 0 0 1 121.6 266 Tm (The first note runs on to a second line of the) Tj \
1 0 0 1 121.6 258 Tm (table, which ends here.) Tj \
1 0 0 1 121.6 250 Tm (The second note is one line long.) Tj \
1 0 0 1 121.6 242 Tm (The third note is also one line long.) Tj ET \
BT /F1 4.98 Tf 1 0 0 1 115.7 269 Tm (1) Tj 1 0 0 1 115.7 253 Tm (2) Tj \
1 0 0 1 115.7 245 Tm (3) Tj ET";

fn page() -> Vec<u8> {
    let mut buf = Vec::new();
    let mut off = vec![0usize; 6];
    buf.extend_from_slice(b"%PDF-1.4\n");
    obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
         /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>",
    );
    stream(&mut buf, &mut off, 4, CONTENT);
    obj(
        &mut buf,
        &mut off,
        5,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Times-Roman /Encoding /WinAnsiEncoding >>",
    );
    write_xref(&mut buf, &off);
    buf
}

#[test]
fn test_a_raised_note_marker_stays_with_its_line() {
    let text = PdfDocument::from_bytes(page())
        .expect("open")
        .extract_text(0)
        .expect("text");
    let line = |t: &str| {
        text.lines()
            .find(|l| l.contains(t))
            .unwrap_or_else(|| panic!("{t:?} lost: {text}"))
            .trim()
            .to_string()
    };
    assert_eq!(line("table, which ends"), "table, which ends here.", "{text}");
    assert!(line("The second note").starts_with('2'), "the marker opens its note: {text}");
    assert!(line("The third note").starts_with('3'), "the marker opens its note: {text}");
}
