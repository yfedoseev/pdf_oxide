//! A block of code set in a monospace face, one of whose lines ends in an
//! identifier's hyphen (`(get-day-` then `count))` on the next line). HTML
//! writes the block as `<pre>`, the text as drawn; the hyphenation pass over
//! the finished page joined the two lines and took the hyphen out of the
//! identifier (`get-daycount`). The block keeps its lines and its hyphen.

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::PdfDocument;

const CONTENT: &[u8] = b"BT /F1 10 Tf 57 700 Td 12 TL \
(\\(defun day-stamp \\(\\)) Tj T* \
(  \\(let \\(\\(n \\(read-day-count \\(get-day-) Tj T* \
(count\\)\\)\\)\\)) Tj T* \
(    \\(list n\\)\\)\\)) Tj ET";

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
        "<< /Type /Font /Subtype /Type1 /BaseFont /Courier /Encoding /WinAnsiEncoding >>",
    );
    write_xref(&mut buf, &off);
    buf
}

#[test]
fn test_a_code_line_ending_in_a_hyphen_keeps_it_in_html() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let html = doc.to_html(0, &Default::default()).expect("html");
    assert!(html.contains("<pre>"), "the block is code: {html}");
    assert!(!html.contains("get-daycount"), "the identifier keeps its hyphen: {html}");
    assert!(html.contains("(get-day-"), "{html}");
}
