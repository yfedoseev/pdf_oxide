//! A compound glyph name in an embedded Type 1 program's built-in encoding
//! reads as all its components.
//!
//! Input: a Type 1 font embedding a program whose built-in encoding puts
//! `o`, `c`, `e` at their ASCII codes and the compound glyph `f_f_i` at a
//! code of its own, with no `/ToUnicode`. The page shows "o", the compound
//! code, "c", "e".
//!
//! Expected: `office`. ISO 32000-1:2008 §9.6.6.1 reads a code through the
//! program's built-in encoding when the font has no `/Encoding`, and through
//! it over a named base encoding otherwise; the Adobe Glyph List
//! specification, section 2, gives `f_f_i` the characters f, f, i. A
//! single-character map cannot hold that, and leaving the code out read
//! nothing there — or, under `/WinAnsiEncoding`, that encoding's letter.

mod common;

use pdf_oxide::PdfDocument;

/// A one-page file whose Type 1 font has `encoding` (an entry, or empty) and
/// embeds a program whose built-in encoding puts `f_f_i` at `code`.
fn page(encoding: &str, code: u8) -> Vec<u8> {
    let program = format!(
        "%!PS-AdobeFont-1.0: SampleSerif 001.000\n\
         /FontName /SampleSerif def\n\
         /Encoding 256 array\n\
         0 1 255 {{1 index exch /.notdef put}} for\n\
         dup {code} /f_f_i put\n\
         dup 99 /c put\n\
         dup 101 /e put\n\
         dup 111 /o put\n\
         readonly def\n\
         currentfile eexec\n"
    );
    let widths: String = (1..=255).map(|_| "500 ").collect();
    let content = format!("BT /F1 24 Tf 72 700 Td <6F{code:02X}6365> Tj ET\n");
    let mut buf = Vec::new();
    let mut off = vec![0usize; 8];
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
    common::stream(&mut buf, &mut off, 4, content.as_bytes());
    common::obj(
        &mut buf,
        &mut off,
        5,
        &format!(
            "<< /Type /Font /Subtype /Type1 /BaseFont /SampleSerif {encoding} \
             /FirstChar 1 /LastChar 255 /Widths [{widths}] /FontDescriptor 6 0 R >>"
        ),
    );
    common::obj(
        &mut buf,
        &mut off,
        6,
        "<< /Type /FontDescriptor /FontName /SampleSerif /Flags 32 \
         /FontBBox [0 -200 1000 900] /ItalicAngle 0 /Ascent 900 /Descent -200 \
         /CapHeight 700 /StemV 80 /FontFile 7 0 R >>",
    );
    common::stream(&mut buf, &mut off, 7, program.as_bytes());
    common::write_xref(&mut buf, &off);
    buf
}

fn text(encoding: &str, code: u8) -> String {
    PdfDocument::from_bytes(page(encoding, code))
        .expect("parse")
        .extract_text(0)
        .expect("extract")
}

#[test]
fn test_a_compound_name_in_the_builtin_encoding_reads_as_its_components() {
    let t = text("", 1);
    assert!(
        t.contains("office"),
        "with no /Encoding the built-in encoding's `f_f_i` at code 1 is `ffi`. Got {t:?}"
    );
}

#[test]
fn test_a_compound_name_in_the_builtin_encoding_wins_over_a_named_base() {
    let t = text("/Encoding /WinAnsiEncoding", 0x41);
    assert!(
        t.contains("office"),
        "the program's `f_f_i` at 0x41 is `ffi`, not WinAnsiEncoding's `A`. Got {t:?}"
    );
}
