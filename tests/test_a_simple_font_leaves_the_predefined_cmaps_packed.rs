//! Only a font that maps its codes through a predefined CMap unpacks the
//! tables of the predefined CMaps (ISO 32000-1:2008 §9.7.5.2).
//!
//! The writing mode of every font's encoding was looked up in them, and so was
//! `Identity-H`, which has no table, so the first page of a process paid for
//! tables most documents never use. The test
//! is alone in its file: the tables are unpacked once in a process.

#![cfg(feature = "test-support")]

mod common;

use common::raw_pdf::{one_page, stream_body, HELVETICA};
use pdf_oxide::work::{count, reset, Work};
use pdf_oxide::PdfDocument;

/// The text of a page that shows `string` in `font`, and how often reading it
/// unpacked the tables.
fn read(string: &str, font: &str, more: Vec<Vec<u8>>) -> (String, usize) {
    let page = one_page(
        "/Resources << /Font << /F1 5 0 R >> >>",
        &format!("BT /F1 12 Tf 72 700 Td {string} Tj ET"),
        font,
        more,
    );
    let doc = PdfDocument::from_bytes(page).expect("open");
    reset();
    let text = doc.extract_text(0).expect("text");
    (text.trim().to_string(), count(Work::PredefinedCmapUnpacks))
}

#[test]
fn test_the_tables_are_unpacked_for_the_first_font_that_uses_them() {
    let win_ansi =
        "<< /Type /Font /Subtype /TrueType /BaseFont /Arial /Encoding /WinAnsiEncoding >>";
    assert_eq!(read("(Hello)", HELVETICA, vec![]), ("Hello".to_string(), 0));
    assert_eq!(read("(Hello)", win_ansi, vec![]), ("Hello".to_string(), 0));

    let identity = "<< /Type /Font /Subtype /Type0 /BaseFont /Song /Encoding /Identity-H \
                    /DescendantFonts [6 0 R] /ToUnicode 7 0 R >>";
    let own = b"<< /Type /Font /Subtype /CIDFontType2 /BaseFont /Song \
                /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> >>";
    let to_unicode = stream_body("", b"1 beginbfchar <0041> <0042> endbfchar");
    assert_eq!(read("<0041>", identity, vec![own.to_vec(), to_unicode]), ("B".to_string(), 0));

    let composite = "<< /Type /Font /Subtype /Type0 /BaseFont /Song /Encoding /GBK-EUC-H \
                     /DescendantFonts [6 0 R] >>";
    let descendant = b"<< /Type /Font /Subtype /CIDFontType0 /BaseFont /Song \
                       /CIDSystemInfo << /Registry (Adobe) /Ordering (GB1) /Supplement 2 >> >>";
    let gbk = || read("<B0A1>", composite, vec![descendant.to_vec()]);
    assert_eq!(gbk(), ("\u{554A}".to_string(), 1));
    assert_eq!(gbk(), ("\u{554A}".to_string(), 0));
}
