//! A glyph whose text is a control character still draws ink.
//!
//! Blank runs attach to rows last because they draw nothing. A run is blank
//! when its text is space; a glyph a font maps to `\r` is not space — it is a
//! drawn delimiter (here, the bars of a norm) whose Unicode mapping is wrong.
//! Classed by `trim()`, the bars were held back as blank, and a numerator
//! raised 6.7 pt over its line — which reached the line's row only through
//! the bars beside it — seeded a row of its own above the line and read ahead
//! of it: `L ≤ 2t 1,1` instead of `≤ 2t L1,1`.
//!
//! The fixture's font draws the bars at code 13 and maps that code to U+000D
//! in its ToUnicode CMap, as the documents do. A code the font leaves
//! unmapped and undrawn is no text at all, which is a different case.

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::PdfDocument;

/// One page in a Helvetica whose code 13 draws a bar (`/Differences`) and
/// whose ToUnicode CMap maps that code to U+000D — the wrong mapping the
/// drawn delimiters of the real documents carry.
fn one_page(content: &str) -> Vec<u8> {
    let cmap = "/CIDInit /ProcSet findresource begin 12 dict begin begincmap \
                /CMapName /Synth def 1 begincodespacerange <00> <FF> endcodespacerange \
                1 bfchar <0D> <000D> endbfchar 1 bfrange <20> <7E> <0020> endbfrange \
                endcmap CMapName currentdict /CMap defineresource pop end end";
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
         /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>",
    );
    stream(&mut buf, &mut off, 4, content.as_bytes());
    obj(
        &mut buf,
        &mut off,
        5,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /ToUnicode 6 0 R \
         /Encoding << /BaseEncoding /WinAnsiEncoding /Differences [13 /bar] >> >>",
    );
    stream(&mut buf, &mut off, 6, cmap.as_bytes());
    write_xref(&mut buf, &off);
    buf
}

/// `<= 2t L_{1,1} sup M(s) |f(s) - g(s)|`: the `L` a raised numerator, the
/// two bars drawn as glyphs whose text is byte 13, a tilde accent above the
/// `g`, and the rest on the line.
fn page() -> Vec<u8> {
    one_page(
        "BT /F1 9.96 Tf 1 0 0 1 90 560 Tm (For the remainder we have the bound) Tj ET \
         BT /F1 9.96 Tf 1 0 0 1 158 506.11 Tm (<= 2t) Tj ET \
         BT /F1 9.96 Tf 1 0 0 1 178.8 512.85 Tm (L) Tj ET \
         BT /F1 6.97 Tf 1 0 0 1 184.7 511.35 Tm (1,1) Tj ET \
         BT /F1 9.96 Tf 1 0 0 1 202.4 506.11 Tm (sup M\\(s\\)) Tj ET \
         BT /F1 9.96 Tf 1 0 0 1 277.9 511.59 Tm (\\r) Tj ET \
         BT /F1 9.96 Tf 1 0 0 1 277.9 505.61 Tm (\\r) Tj ET \
         BT /F1 9.96 Tf 1 0 0 1 283.4 506.11 Tm (f\\(s\\) -) Tj ET \
         BT /F1 9.96 Tf 1 0 0 1 326.7 508.74 Tm (~) Tj ET \
         BT /F1 9.96 Tf 1 0 0 1 324.6 506.11 Tm (g\\(s\\)) Tj ET \
         BT /F1 9.96 Tf 1 0 0 1 353.5 511.59 Tm (\\r) Tj ET \
         BT /F1 9.96 Tf 1 0 0 1 353.5 505.61 Tm (\\r) Tj ET \
         BT /F1 9.96 Tf 1 0 0 1 90 460 Tm (which closes the estimate for the first term.) Tj ET",
    )
}

fn words(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

#[test]
fn test_a_raised_numerator_reads_after_the_line_start_in_markdown() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let md = words(&doc.to_markdown(0, &Default::default()).expect("markdown"));
    let (le, l) = (md.find("<= 2t"), md.find('L'));
    assert!(
        matches!((le, l), (Some(a), Some(b)) if a < b),
        "the numerator read ahead of its line: {md:?}"
    );
}
