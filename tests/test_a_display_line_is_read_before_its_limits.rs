//! A display line `lim ‖u‖ = 0,` set under a line of text, with the limit
//! `t→∞` under the operator and starting a little left of it: the line is
//! read whole, then its limit, and the limit's first letter is not glued to
//! the operator (`tlim`).

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::PdfDocument;

const CONTENT: &[u8] = b"BT /F1 10.91 Tf 72 720 Td 13 TL \
(A paragraph of body text opens the page and runs on for a few lines) Tj T* \
(so that the page has a body size of its own, and then it says that) Tj T* \
(the comparison holds in the region, and moreover, using) Tj ET \
BT /F1 10.91 Tf 1 0 0 1 246.9 668.8 Tm (lim) Tj \
1 0 0 1 266.3 668.8 Tm (|u\\(t\\) - d| = 0,) Tj ET \
BT /F1 7.97 Tf 1 0 0 1 244.4 662.1 Tm (t) Tj 1 0 0 1 247.5 662.1 Tm (->oo) Tj ET \
BT /F1 10.91 Tf 72 640 Td (we find that the solution tends to the constant state.) Tj ET";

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
fn test_a_display_line_is_read_before_its_limits() {
    let text = PdfDocument::from_bytes(page())
        .expect("open")
        .extract_text(0)
        .expect("text");
    assert!(!text.contains("tlim"), "the limit is not glued to its operator: {text}");
    let lim = text.find("lim").expect("the operator");
    let zero = text.find("= 0,").expect("the display line");
    let limit = text.find("->oo").expect("the limit");
    assert!(lim < zero && zero < limit, "the line, then its limit: {text}");
}
