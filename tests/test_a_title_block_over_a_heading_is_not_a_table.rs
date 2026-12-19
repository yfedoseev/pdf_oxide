//! A page's title block over a chapter heading is not read as a table.
//!
//! A generated report heads every page with a three-line title block set
//! beside a logo — the document's title and number, its author, its web
//! address — over the chapter heading of the page. Read from text, the
//! block's words line up in columns by chance, and the table reader made a
//! grid of them that its gates turned away. Joining two of those columns —
//! the second word of two lines a word space after the first — packed the
//! grid tight enough to pass: a table of the title block and the heading
//! under it on every page. A column of words that go on another column is
//! a value repeated down the rows of a table, on three rows at least; two
//! lines of a title block are no such column.
//! The page: the title block of three lines, the chapter heading, a rule
//! and a page number at the foot.
//! Expected: no Markdown table.

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

fn page() -> Vec<u8> {
    let content = "0.85 w 42.52 28.35 m 552.76 28.35 l S\n\
        BT /F1 11 Tf 136.06 816.80 Td (Sample Report 045) Tj ET\n\
        BT /F1 10 Tf 136.06 804.19 Td (by Example Author - Example.com) Tj ET\n\
        BT /F1 10 Tf 136.06 791.69 Td (www.example.org) Tj ET\n\
        BT /F1 20 Tf 45.35 744.01 Td (Chapter 2) Tj ET\n\
        BT /F1 8 Tf 430.43 20.31 Td (                             page 7 / 16) Tj ET\n";
    let mut buf = Vec::new();
    let mut off = vec![0usize; 6];
    buf.extend_from_slice(b"%PDF-1.4\n");
    obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595.28 841.89] \
         /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>",
    );
    stream(&mut buf, &mut off, 4, content.as_bytes());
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
fn test_a_title_block_over_a_heading_is_not_a_table() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let md = doc
        .to_markdown(0, &ConversionOptions::default())
        .expect("markdown");
    assert!(
        !md.lines().any(|l| l.starts_with('|')),
        "the title block is read as a table: {md}"
    );
    assert!(md.contains("Sample Report 045"), "{md}");
}
