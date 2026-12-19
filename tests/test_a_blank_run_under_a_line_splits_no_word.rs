//! A line drawn as one long run that ends inside a word (`… with little e`),
//! the rest of the word in runs of their own (`ff` from a second font, then
//! `ort …`), and a blank run drawn lower in the stream that lies under the
//! long run. The blank run draws no gap where it lies, yet read at its own
//! left edge it came after the long run and split the word: `e ffort`.

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::PdfDocument;

const CONTENT: &[u8] =
    b"BT /F1 10 Tf 98 700 Td (Each step of the plan is taken with little e) Tj ET \
BT /F1 9 Tf 204 698.4 Td ( ) Tj ET \
BT /F2 10 Tf 263.26 700 Td (ff) Tj ET \
BT /F1 10 Tf 268.82 700 Td (ort before the last step of all.) Tj ET \
BT /F1 10 Tf 98 686 Td (The next line of the paragraph goes on from here to the end.) Tj ET";

fn page() -> Vec<u8> {
    let mut buf = Vec::new();
    let mut off = vec![0usize; 7];
    buf.extend_from_slice(b"%PDF-1.4\n");
    obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
         /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> /Contents 4 0 R >>",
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
        "<< /Type /Font /Subtype /Type1 /BaseFont /AAAAAA+Times-Roman /Encoding /WinAnsiEncoding >>",
    );
    write_xref(&mut buf, &off);
    buf
}

#[test]
fn test_a_blank_run_under_a_line_splits_no_word() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let opts = Default::default();
    for (surface, out) in [
        ("text", doc.extract_text(0).expect("text")),
        ("markdown", doc.to_markdown(0, &opts).expect("markdown")),
        ("html", doc.to_html(0, &opts).expect("html")),
    ] {
        assert!(out.contains("effort before"), "{surface}: {out}");
    }
}

/// The same seam on a tagged page: one marked-content sequence draws a
/// contents entry as one long run ending in a letter, a blank run lower down
/// under it, then a raised digit and the rest of the word. The blank run parts
/// nothing there either.
#[test]
fn test_a_blank_run_under_a_tagged_line_splits_no_word() {
    let content = b"/P <</MCID 0>> BDC BT /F1 10 Tf 72 700 Td \
(Table 3. Wiring of the panel in setup \\(Q4 / X) Tj ET \
BT /F1 10 Tf 250 696.5 Td ( ) Tj ET \
BT /F1 6.5 Tf 266.54 703.5 Td (2) Tj ET \
BT /F1 10 Tf 270.15 700 Td (Y Link to the Host\\)) Tj ET EMC";
    let mut buf = Vec::new();
    let mut off = vec![0usize; 8];
    buf.extend_from_slice(b"%PDF-1.7\n");
    obj(
        &mut buf,
        &mut off,
        1,
        "<< /Type /Catalog /Pages 2 0 R /MarkInfo << /Marked true >> /StructTreeRoot 6 0 R >>",
    );
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> /StructParents 0 >>",
    );
    stream(&mut buf, &mut off, 4, content);
    obj(
        &mut buf,
        &mut off,
        5,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
    );
    obj(&mut buf, &mut off, 6, "<< /Type /StructTreeRoot /K [7 0 R] >>");
    obj(&mut buf, &mut off, 7, "<< /Type /StructElem /S /P /P 6 0 R /Pg 3 0 R /K 0 >>");
    write_xref(&mut buf, &off);
    let doc = PdfDocument::from_bytes(buf).expect("open");
    let opts = Default::default();
    for (surface, out) in [
        ("text", doc.extract_text(0).expect("text")),
        ("markdown", doc.to_markdown(0, &opts).expect("markdown")),
        ("html", doc.to_html(0, &opts).expect("html")),
    ] {
        assert!(!out.contains("X 2"), "{surface}: {out:?}");
        assert!(out.contains("Q4 / X"), "{surface}: {out:?}");
    }
}
