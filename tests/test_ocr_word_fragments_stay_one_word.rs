//! An OCR text layer that sets one word as several fragments reads as that
//! word.
//!
//! OCR producers re-position every few glyphs of a word with `Td` (ISO
//! 32000-1:2008 §9.4.2) so the invisible text tracks the scanned image; the
//! fragments abut or overlap slightly. Nothing between them is a word space.
//! The fixture is the construct from a scanned Italian record, in a
//! non-embedded Times-Roman under WinAnsiEncoding: `dell'associaz` + `i` +
//! `onc`, and `d` + `ell'eserc` + `i` + `zio`.

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::PdfDocument;

fn page() -> Vec<u8> {
    let content = b"BT /F1 1 Tf 3 Tr \
        0.016 Tc 11.8 0 0 11.8 256.21 503.29 Tm (dell'associaz)Tj \
        0 Tc 5.248 0 Td (i)Tj \
        -0.0096 Tc 0.243 0 Td (onc )Tj ET \
        BT /F1 1 Tf 3 Tr \
        11.8 0 0 11.8 343.33 482.4 Tm (d)Tj \
        0.0185 Tc 0.486 0 Td (ell'eserc)Tj \
        0 Tc 3.481 0 Td (i)Tj \
        0.0055 Tc 0.247 0 Td (zio )Tj ET";
    let mut buf = b"%PDF-1.4\n".to_vec();
    let mut off = vec![0usize; 6];
    obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 596 842] \
         /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>",
    );
    stream(&mut buf, &mut off, 4, content);
    obj(
        &mut buf,
        &mut off,
        5,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Times-Roman /Encoding /WinAnsiEncoding >>",
    );
    write_xref(&mut buf, &off);
    buf
}

#[test]
fn test_ocr_word_fragments_read_as_one_word() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let text = doc.extract_text(0).expect("text");
    let words: Vec<&str> = text.split_whitespace().collect();
    assert!(words.contains(&"dell'associazionc"), "{text:?}");
    assert!(words.contains(&"dell'esercizio"), "{text:?}");
}
