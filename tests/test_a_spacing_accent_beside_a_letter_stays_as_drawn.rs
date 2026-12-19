//! A spacing accent drawn with its own advance beside an unaccented letter is
//! two glyphs side by side and reads as drawn: `patient´s` (an apostrophe set
//! as an acute) is not `patientś`.
//!
//! Helvetica's acute (WinAnsi 0xB4) advances 333/1000 em; the line draws it
//! between `patient` and `s`.

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

fn page() -> Vec<u8> {
    let content = b"BT /F1 11 Tf 72 700 Td (The patient\xb4s chart stays here.) Tj ET\n";
    let mut buf = Vec::new();
    let mut off = vec![0usize; 6];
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
    stream(&mut buf, &mut off, 4, content);
    obj(
        &mut buf,
        &mut off,
        5,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
    );
    write_xref(&mut buf, &off);
    buf
}

#[test]
fn test_a_spacing_accent_beside_a_letter_stays_as_drawn() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let opts = ConversionOptions::default();
    for (name, out) in [
        ("text", doc.extract_text(0).expect("text")),
        ("markdown", doc.to_markdown(0, &opts).expect("markdown")),
        ("html", doc.to_html(0, &opts).expect("html")),
    ] {
        assert!(
            out.contains("patient\u{00B4}s") && !out.contains("patient\u{015B}"),
            "{name}: the accent beside the `s` stays as drawn: {out:?}"
        );
    }
}
