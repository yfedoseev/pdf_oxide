//! Two documents read one after the other in one process, whose Type0 fonts
//! match in everything on the font dictionary and differ in the descendant
//! CIDFont reached through a referenced `/DescendantFonts` array, decode
//! through their own descendants.
//!
//! The process-wide font cache keyed a font by a list of its fields; a
//! descendant reached through a reference added nothing to the key, so the
//! second document read its codes through the first one's CIDFont. The key is
//! now the resolved font graph (ISO 32000-1:2008 §9.7.6: the descendant's
//! `CIDSystemInfo` names the collection its CIDs belong to).

mod common;

use pdf_oxide::PdfDocument;

/// One page showing CID 843 in a Type0 font with no `/ToUnicode`, its
/// descendant in the Adobe collection `ordering`, reached as
/// `/DescendantFonts 8 0 R`.
fn page(ordering: &str) -> Vec<u8> {
    let mut buf = Vec::new();
    let mut off = vec![0usize; 9];
    buf.extend_from_slice(b"%PDF-1.4\n");
    common::obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    common::obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    common::obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
         /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>",
    );
    common::stream(&mut buf, &mut off, 4, b"BT /F1 24 Tf 72 700 Td <034B> Tj ET\n");
    common::obj(
        &mut buf,
        &mut off,
        5,
        "<< /Type /Font /Subtype /Type0 /BaseFont /SharedCJK \
         /Encoding /Identity-H /DescendantFonts 8 0 R >>",
    );
    common::obj(
        &mut buf,
        &mut off,
        6,
        &format!(
            "<< /Type /Font /Subtype /CIDFontType0 /BaseFont /SharedCJK \
             /CIDSystemInfo << /Registry (Adobe) /Ordering ({ordering}) /Supplement 2 >> \
             /FontDescriptor 7 0 R /DW 1000 >>"
        ),
    );
    common::obj(
        &mut buf,
        &mut off,
        7,
        "<< /Type /FontDescriptor /FontName /SharedCJK /Flags 4 \
         /FontBBox [0 -200 1000 900] /ItalicAngle 0 /Ascent 900 /Descent -200 \
         /CapHeight 700 /StemV 80 >>",
    );
    common::obj(&mut buf, &mut off, 8, "[6 0 R]");
    common::write_xref(&mut buf, &off);
    buf
}

fn text(pdf: Vec<u8>) -> String {
    let doc = PdfDocument::from_bytes(pdf).expect("parse");
    doc.extract_text(0).expect("extract").trim().to_string()
}

#[test]
fn test_each_document_reads_through_its_own_descendant() {
    let japan = text(page("Japan1"));
    assert_eq!(japan, "\u{3042}", "Adobe-Japan1 CID 843 is U+3042");
    let gb = text(page("GB1"));
    assert!(!gb.is_empty(), "the Adobe-GB1 page read nothing");
    assert_ne!(gb, japan, "the Adobe-GB1 page read through the Adobe-Japan1 descendant");
}
