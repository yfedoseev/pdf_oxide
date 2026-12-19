//! A composite font (`Type0`, `/Identity-H`) over a TrueType CIDFont with no
//! font program, no `/FontDescriptor` and no `/ToUnicode`: nothing says what
//! its codes are (ISO 32000-1:2008 §9.10.2 gives no mapping). A producer
//! that numbers CIDs by Unicode is common, and other readers take such codes
//! as code points; dropping them would lose every word the font draws. The
//! codes read as their code points, so a line set in such a font keeps its
//! words on every text surface.

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

// Two lines in the unidentified font, each code a Unicode code point:
// "Пример строки" and "Другая строка"; a line in a known font beside them.
const CONTENT: &[u8] = b"BT /F1 11 Tf 72 720 Td (A plain line of the article) Tj ET \
BT /F2 11 Tf 72 700 Td <041F04400438043C043504400020044104420440043E043A0438> Tj ET \
BT /F2 11 Tf 72 686 Td <04140440044304330430044F0020044104420440043E043A0430> Tj ET";

fn page() -> Vec<u8> {
    let mut buf = Vec::new();
    let mut off = vec![0usize; 8];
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
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
    );
    obj(
        &mut buf,
        &mut off,
        6,
        "<< /Type /Font /Subtype /Type0 /BaseFont /Sub+Body /Encoding /Identity-H \
         /DescendantFonts [7 0 R] >>",
    );
    obj(
        &mut buf,
        &mut off,
        7,
        "<< /Type /Font /Subtype /CIDFontType2 /BaseFont /Sub+Body \
         /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> /DW 500 >>",
    );
    write_xref(&mut buf, &off);
    buf
}

#[test]
fn test_codes_of_an_unidentified_cid_font_read_as_their_code_points() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let options = ConversionOptions::default();
    for (surface, out) in [
        ("text", doc.extract_text(0).expect("text")),
        ("markdown", doc.to_markdown(0, &options).expect("markdown")),
        ("html", doc.to_html(0, &options).expect("html")),
    ] {
        for words in ["Пример строки", "Другая строка"] {
            assert!(out.contains(words), "{surface}: the line {words:?} is read: {out:?}");
        }
        assert!(out.contains("A plain line of the article"), "{surface}: {out:?}");
    }
}
