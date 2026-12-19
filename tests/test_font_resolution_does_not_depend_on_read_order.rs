//! A form's fonts resolve the same way whichever page was read before it.
//!
//! The font loader caches the fonts a `/Font` dictionary resolves to, keyed by
//! its font names and verified by the fonts' identity. It stored only the fonts
//! that were not already in the extractor when the dictionary was loaded — so a
//! form whose `/F1` was loaded under a page that already had an `/F1` cached an
//! empty set for `{F1}`. The next form with an identical `/F1`, under a page
//! with no `/F1` of its own, hit that entry and ran with no font at all: its
//! glyphs got the default width and its codes the fallback decoding, but only
//! when the earlier page happened to be read first.

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::PdfDocument;

const HELVETICA: &str =
    "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>";

/// Page 0 has its own `/F1` (Courier) and draws a form whose `/F1` is
/// Helvetica. Page 1 has no fonts and draws a form whose `/F1` is an identical
/// Helvetica in a separate object.
fn document() -> Vec<u8> {
    let mut buf = b"%PDF-1.4\n".to_vec();
    let mut off = vec![0usize; 12];
    obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 300] \
         /Resources << /Font << /F1 5 0 R >> /XObject << /Fm0 7 0 R >> >> /Contents 6 0 R >>",
    );
    obj(
        &mut buf,
        &mut off,
        4,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 300] \
         /Resources << /XObject << /Fm1 10 0 R >> >> /Contents 9 0 R >>",
    );
    obj(
        &mut buf,
        &mut off,
        5,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Courier /Encoding /WinAnsiEncoding >>",
    );
    stream(&mut buf, &mut off, 6, b"BT /F1 12 Tf 20 250 Td (Page one) Tj ET /Fm0 Do");
    form(&mut buf, &mut off, 7, 8, b"BT /F1 12 Tf 20 100 Td (WWW 10) Tj ET");
    obj(&mut buf, &mut off, 8, HELVETICA);
    stream(&mut buf, &mut off, 9, b"/Fm1 Do");
    form(&mut buf, &mut off, 10, 11, b"BT /F1 12 Tf 20 100 Td (WWW 10) Tj ET");
    obj(&mut buf, &mut off, 11, HELVETICA);
    write_xref(&mut buf, &off);
    buf
}

fn form(buf: &mut Vec<u8>, off: &mut [usize], id: usize, font: usize, body: &[u8]) {
    off[id] = buf.len();
    buf.extend_from_slice(
        format!(
            "{id} 0 obj\n<< /Type /XObject /Subtype /Form /BBox [0 0 300 300] \
             /Resources << /Font << /F1 {font} 0 R >> >> /Length {} >>\nstream\n",
            body.len()
        )
        .as_bytes(),
    );
    buf.extend_from_slice(body);
    buf.extend_from_slice(b"\nendstream\nendobj\n");
}

fn glyphs(doc: &PdfDocument, page: usize) -> Vec<String> {
    doc.extract_chars(page)
        .expect("chars")
        .iter()
        .map(|c| format!("{}@{:.2}+{:.2}", c.char, c.bbox.x, c.bbox.width))
        .collect()
}

#[test]
fn test_form_font_resolves_the_same_after_another_page_was_read() {
    let fresh = glyphs(&PdfDocument::from_bytes(document()).expect("open"), 1);
    let doc = PdfDocument::from_bytes(document()).expect("open");
    let _ = doc.extract_chars(0);
    let after = glyphs(&doc, 1);
    assert_eq!(after, fresh, "page 2 read after page 1 differs from page 2 read alone");
}

#[test]
fn test_form_font_is_the_forms_own_font() {
    let doc = PdfDocument::from_bytes(document()).expect("open");
    let _ = doc.extract_chars(0);
    let chars = doc.extract_chars(1).expect("chars");
    let w = chars.iter().find(|c| c.char == 'W').expect("a W");
    // Helvetica's W is 944/1000 em: 11.33 pt at 12 pt. The default width a
    // glyph gets with no font is half that.
    assert!((w.bbox.width - 11.33).abs() < 0.2, "W is {:.2} wide", w.bbox.width);
}
