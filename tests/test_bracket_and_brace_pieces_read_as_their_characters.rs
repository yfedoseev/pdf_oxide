//! The pieces a large bracket or brace is built from read as the characters
//! Unicode encodes for them, on every surface, where the font's glyph names
//! say what they are: through a ToUnicode CMap that maps them to Adobe's
//! private-use code points, and through the glyph names alone. A private-use
//! code point shows to a reader as an empty box.
//!
//! The font is a TeX-style extension font: `/Differences` names the pieces,
//! and its ToUnicode CMap maps two of them to Adobe's U+F8EE and U+F8F4, the
//! way the producer of a real page does. The third piece has no CMap entry and
//! is read by its name.

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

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
    let content = "BT /F1 12 Tf 72 700 Td (The cases are) Tj ET\n\
                   BT /F2 12 Tf 160 700 Td (234) Tj ET\n\
                   BT /F1 12 Tf 200 700 Td (as listed.) Tj ET\n";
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
        "<< /Type /Font /Subtype /Type1 /BaseFont /ExtensionPieces /FirstChar 50 /LastChar 52 \
         /Widths [500 500 500] \
         /Encoding << /Type /Encoding /Differences [50 /bracketlefttp /braceex /bracerightbt] >> \
         /ToUnicode 7 0 R >>",
    );
    let cmap = "/CIDInit /ProcSet findresource begin 12 dict begin begincmap\n\
                1 begincodespacerange <00> <FF> endcodespacerange\n\
                2 beginbfchar <32> <F8EE> <33> <F8F4> endbfchar\n\
                endcmap CMapName currentdict /CMap defineresource pop end end";
    stream(&mut buf, &mut off, 7, cmap.as_bytes());
    write_xref(&mut buf, &off);
    buf
}

#[test]
fn test_bracket_and_brace_pieces_read_as_their_characters_on_every_surface() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let opts = ConversionOptions::default();
    for (name, out) in [
        ("text", doc.extract_text(0).expect("text")),
        ("markdown", doc.to_markdown(0, &opts).expect("markdown")),
        ("html", doc.to_html(0, &opts).expect("html")),
    ] {
        for piece in ['\u{23A1}', '\u{23AA}', '\u{23AD}'] {
            assert!(out.contains(piece), "{name}: {piece:?} missing: {out:?}");
        }
        assert!(
            !out.chars().any(|c| ('\u{E000}'..='\u{F8FF}').contains(&c)),
            "{name}: a private-use code point is left: {out:?}"
        );
    }
}
