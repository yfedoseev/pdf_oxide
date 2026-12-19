//! The PDF/X validator finds a page through the document's page-tree walk.
//!
//! It had its own: a recursive descent that trusted every intermediate node's
//! `/Count` as a subtree size (`*count as usize`, then `current_index + count`)
//! and kept no record of the nodes it had entered. A `/Count -1` became
//! `usize::MAX` and the addition overflowed — a panic in a debug build, a
//! wrapped index that skipped the page in a release one — and a `/Pages` node
//! listing itself among its `/Kids` recursed until the stack ran out.
//! ISO 32000-1:2008 §7.7.3.2 makes `/Count` the number of leaf nodes under the
//! node, so a negative one is simply wrong, and a node cannot be its own
//! descendant; `PdfDocument`'s walker already refuses both. The validator now
//! asks it.

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::compliance::{validate_pdf_x, PdfXLevel};
use pdf_oxide::PdfDocument;

/// Catalog → root `/Pages` holding a page and then an intermediate `/Pages`
/// described by `middle`, which holds a second page. The first page puts the
/// walk's running index at 1 when it reaches the intermediate node, which is
/// where a `/Count` taken for a size is added to it.
fn tree(middle: &str) -> Vec<u8> {
    let page = |parent: u32| {
        format!(
            "<< /Type /Page /Parent {parent} 0 R /MediaBox [0 0 612 792] \
             /Resources << /Font << /F1 6 0 R >> >> /Contents 5 0 R >>"
        )
    };
    let mut buf = b"%PDF-1.4\n".to_vec();
    let mut off = vec![0usize; 8];
    obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [7 0 R 3 0 R] /Count 2 >>");
    obj(&mut buf, &mut off, 3, middle);
    obj(&mut buf, &mut off, 4, &page(3));
    stream(&mut buf, &mut off, 5, b"BT /F1 12 Tf 72 700 Td (Hello) Tj ET");
    obj(
        &mut buf,
        &mut off,
        6,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
    );
    obj(&mut buf, &mut off, 7, &page(2));
    write_xref(&mut buf, &off);
    buf
}

#[test]
fn test_negative_count_does_not_overflow_the_pdf_x_page_walk() {
    let bytes = tree("<< /Type /Pages /Parent 2 0 R /Kids [4 0 R] /Count -1 >>");
    let doc = PdfDocument::from_bytes(bytes).expect("open");
    // A verdict or an error are both answers; a panic is not.
    let _ = validate_pdf_x(&doc, PdfXLevel::X1a2001);
}

#[test]
fn test_a_pages_node_that_lists_itself_does_not_recurse_forever() {
    let bytes = tree("<< /Type /Pages /Parent 2 0 R /Kids [3 0 R 4 0 R] /Count 1 >>");
    let doc = PdfDocument::from_bytes(bytes).expect("open");
    let _ = validate_pdf_x(&doc, PdfXLevel::X1a2001);
}
