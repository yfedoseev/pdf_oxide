//! A digit raised more than half its size between two letters of a word
//! (`X`, a raised `2`, then `Y-link`), each run drawn from where the last
//! one's advance ends, and a note's raised number before a comma. HTML read
//! the raised run as a line of its own and put a space on each side of it
//! (`X <sup>2</sup> Y-link`, `<sup>1</sup> ,`); it is set on its line.

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::PdfDocument;

const CONTENT: &[u8] =
    b"BT /F1 10 Tf 72 700 Td (The bus is a common standard, and the shared X) Tj ET \
BT /F1 7.5 Tf 291.0 705.18 Td (2) Tj ET \
BT /F1 10 Tf 295.17 700 Td (Y-link is used in many devices.) Tj ET \
BT /F1 10 Tf 72 686 Td (The archive came first) Tj ET \
BT /F1 5 Tf 170.36 691 Td (1) Tj ET \
BT /F1 10 Tf 173.14 686 Td (, and the rest of the work followed from it later.) Tj ET";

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
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
    );
    write_xref(&mut buf, &off);
    buf
}

#[test]
fn test_a_script_raised_high_takes_no_space_in_html() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let html = doc.to_html(0, &Default::default()).expect("html");
    for spaced in ["X <sup>", "</sup> Y", "X 2", "2 Y", "</sup> ,", "1 ,"] {
        assert!(!html.contains(spaced), "{spaced:?}: {html}");
    }
    assert!(html.contains("Y-link"), "{html}");
}
