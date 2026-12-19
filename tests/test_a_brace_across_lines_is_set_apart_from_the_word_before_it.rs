//! A tagged form line followed, a few points on, by a brace drawn ten times the
//! text's size across the lines beside it, then the line's number. The gap
//! before the brace was measured in the brace's size, as a sign after a
//! script is, and the brace was glued to the line's last word. A sign that
//! large is no base of the run before it: the gap is a word space.

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::PdfDocument;

const CONTENT: &[u8] = b"/P <</MCID 0>> BDC BT /F1 9 Tf 64.7 590 Td (Write the count of items from the first table here.) Tj ET \
BT /F1 9 Tf 64.7 566.87 Td (Add the totals from the second table of the report to this line.) Tj ET \
BT /F1 108 Tf 290.4 585.23 Td (}) Tj ET \
BT /F2 9 Tf 317.2 585.23 Td (1) Tj ET EMC";

fn page() -> Vec<u8> {
    let mut buf = Vec::new();
    let mut off = vec![0usize; 9];
    buf.extend_from_slice(b"%PDF-1.7\n");
    obj(
        &mut buf,
        &mut off,
        1,
        "<< /Type /Catalog /Pages 2 0 R /MarkInfo << /Marked true >> /StructTreeRoot 7 0 R >>",
    );
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
         /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> /Contents 4 0 R /StructParents 0 >>",
    );
    stream(&mut buf, &mut off, 4, CONTENT);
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
        "<< /Type /Font /Subtype /Type1 /BaseFont /Times-Bold /Encoding /WinAnsiEncoding >>",
    );
    obj(&mut buf, &mut off, 7, "<< /Type /StructTreeRoot /K [8 0 R] >>");
    obj(&mut buf, &mut off, 8, "<< /Type /StructElem /S /P /P 7 0 R /Pg 3 0 R /K 0 >>");
    write_xref(&mut buf, &off);
    buf
}

#[test]
fn test_a_brace_across_lines_is_set_apart_from_the_word_before_it() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let opts = Default::default();
    for (surface, out) in [
        ("text", doc.extract_text(0).expect("text")),
        ("markdown", doc.to_markdown(0, &opts).expect("markdown")),
        ("html", doc.to_html(0, &opts).expect("html")),
    ] {
        assert!(!out.contains("line.}"), "{surface}: {out:?}");
        assert!(out.contains("this line."), "{surface}: {out:?}");
    }
}
