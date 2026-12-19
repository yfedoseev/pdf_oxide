//! An embedded ZapfDingbats subset with no `/Encoding` and no `/ToUnicode`
//! is read through its program's built-in encoding (ISO 32000-1:2008
//! §9.6.6.1), whose glyph names are the font's own (`a19`, `a23`, Annex
//! D.6): code 51 is a check mark and code 55 a ballot x, not the digits 3 and
//! 7 the codes spell in ASCII.
//!
//! The fixture is a symbolic Type 1 font `XXXXXX+Dingbats` whose program
//! clear text holds the built-in encoding `dup 51 /a19 put dup 55 /a23 put`;
//! a table row draws its marks.

mod common;

use common::{obj, stream, stream_body, write_xref};
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

fn page() -> Vec<u8> {
    let program: &[u8] = b"%!PS-AdobeFont-1.0: XXXXXX+Dingbats 001.001\n\
        /FontName /XXXXXX+Dingbats def\n/Encoding 256 array\n\
        0 1 255 {1 index exch /.notdef put} for\ndup 51 /a19 put\ndup 55 /a23 put\n\
        readonly def\ncurrentdict end\ncurrentfile eexec\n";
    let content = "BT /F1 10 Tf 72 700 Td (Dataset one) Tj ET\n\
                   BT /F2 10 Tf 200 700 Td (3) Tj ET\n\
                   BT /F2 10 Tf 240 700 Td (7) Tj ET\n\
                   BT /F1 10 Tf 280 700 Td (509k rows) Tj ET\n";
    let mut buf = Vec::new();
    let mut off = vec![0usize; 9];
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
    stream(&mut buf, &mut off, 4, content.as_bytes());
    obj(
        &mut buf,
        &mut off,
        5,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
    );
    obj(
        &mut buf,
        &mut off,
        6,
        "<< /Type /Font /Subtype /Type1 /BaseFont /XXXXXX+Dingbats /FirstChar 51 /LastChar 55 \
         /Widths [836 0 0 0 816] /FontDescriptor 7 0 R >>",
    );
    obj(
        &mut buf,
        &mut off,
        7,
        "<< /Type /FontDescriptor /FontName /XXXXXX+Dingbats /Flags 4 /CharSet (/a19/a23) \
         /FontBBox [-1 -143 981 819] /ItalicAngle 0 /Ascent 708 /Descent 0 /CapHeight 708 \
         /StemV 0 /FontFile 8 0 R >>",
    );
    let font_file =
        stream_body(&format!("/Length1 {} /Length2 0 /Length3 0", program.len()), program);
    obj(&mut buf, &mut off, 8, &String::from_utf8(font_file).expect("ascii"));
    write_xref(&mut buf, &off);
    buf
}

#[test]
fn test_an_embedded_dingbats_subset_reads_its_marks() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let text = doc.extract_text(0).expect("text");
    assert!(
        text.contains('\u{2713}') && text.contains('\u{2717}'),
        "the marks read as a check mark and a ballot x: {text:?}"
    );
    let md = doc
        .to_markdown(0, &ConversionOptions::default())
        .expect("markdown");
    assert!(md.contains('\u{2713}'), "markdown keeps the check mark: {md:?}");
}
