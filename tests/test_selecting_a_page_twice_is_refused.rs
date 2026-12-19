//! Selecting a page twice is refused, not written as one page object listed
//! twice.
//!
//! `select_pages` takes a list of page indices in the order the result
//! keeps them. Given an index twice, it wrote the same page object twice
//! under `/Kids`, so the page tree was no longer a tree: ISO 32000-1:2008
//! §7.7.3.2 gives each page one `/Parent`, and the two places shared
//! `/Rotate`, `/MediaBox` and `/Annots`. A page wanted twice is a copy
//! (`duplicate_page`, or `extract_pages_to_bytes`, which writes each repeat
//! as a page object of its own); `select_pages` keeps or drops pages and
//! says so when asked to repeat one.
//! The document: three pages, each a line of its own.
//! Expected: `[1, 0, 1]` is an error and leaves the document as it was;
//! `[2, 0]` selects two pages in that order.

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::editor::DocumentEditor;
use pdf_oxide::PdfDocument;

const LINES: [&str; 3] = ["First page", "Second page", "Third page"];

fn three_pages() -> Vec<u8> {
    let mut buf = Vec::new();
    let mut off = vec![0usize; 10];
    buf.extend_from_slice(b"%PDF-1.4\n");
    obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [4 0 R 6 0 R 8 0 R] /Count 3 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
    );
    for (k, line) in LINES.iter().enumerate() {
        let page = 4 + 2 * k;
        obj(
            &mut buf,
            &mut off,
            page,
            &format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
                 /Resources << /Font << /F1 3 0 R >> >> /Contents {} 0 R >>",
                page + 1
            ),
        );
        let content = format!("BT /F1 12 Tf 72 700 Td ({line}) Tj ET");
        stream(&mut buf, &mut off, page + 1, content.as_bytes());
    }
    write_xref(&mut buf, &off);
    buf
}

#[test]
fn test_selecting_a_page_twice_is_refused() {
    let mut editor = DocumentEditor::from_bytes(three_pages()).expect("open");
    let err = editor.select_pages(&[1, 0, 1]);
    assert!(err.is_err(), "a page selected twice is refused");
    assert_eq!(editor.page_count().expect("count"), 3, "the document is left as it was");

    editor.select_pages(&[2, 0]).expect("two distinct pages");
    let out = PdfDocument::from_bytes(editor.save_to_bytes().expect("save")).expect("reopen");
    assert_eq!(out.page_count().expect("count"), 2);
    assert!(out.extract_text(0).expect("text").contains("Third page"));
    assert!(out.extract_text(1).expect("text").contains("First page"));
}
