//! A chemical formula's subscript set 1.49 pt under a 9.96 pt base — a
//! text subscript, 0.15 em low with the offset rounded — reads `H₂O` at
//! every occurrence. Judged against a 0.15 em limit from whichever run was
//! largest in its band, one drawing read `H₂O`, `H2O` or `H²O`.

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::PdfDocument;

const CONTENT: &[u8] =
    b"BT /F1 9.96 Tf 1 0 0 1 72 700 Tm (Water masers trace the outflow; the H) Tj ET \
    BT /F1 6.97 Tf 1 0 0 1 223.57 698.51 Tm (2) Tj ET \
    BT /F1 9.96 Tf 1 0 0 1 227.06 700 Tm (O masers lie near the core.) Tj ET \
    BT /F1 9.96 Tf 1 0 0 1 72 688 Tm (A second line names the H) Tj ET \
    BT /F1 6.97 Tf 1 0 0 1 179.05 686.51 Tm (2) Tj ET \
    BT /F1 9.96 Tf 1 0 0 1 182.54 688 Tm (O lines again for the reader.) Tj ET \
    BT /F1 9.96 Tf 1 0 0 1 72 676 Tm (A third line ends the paragraph on the methanol and H) Tj ET \
    BT /F1 6.97 Tf 1 0 0 1 288.87 674.51 Tm (2) Tj ET \
    BT /F1 9.96 Tf 1 0 0 1 292.35 676 Tm (O ratio.) Tj ET";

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
fn test_a_text_subscript_reads_the_same_at_every_occurrence() {
    let text = PdfDocument::from_bytes(page())
        .expect("open")
        .extract_text(0)
        .expect("text");
    assert_eq!(text.matches("H\u{2082}O").count(), 3, "every occurrence is H₂O: {text}");
    assert!(!text.contains("H2O") && !text.contains("H\u{00B2}O"), "{text}");
}
