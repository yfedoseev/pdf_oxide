//! A character carries its font's own ascent and descent, as the font
//! declares them, next to the effective values the library measures with.
//! When the font declares none and the library falls back to its default,
//! the declared values are absent, so a caller can tell a real descent from
//! the fallback.
//!
//! ISO 32000-1:2008 Table 122: `/Ascent` is "The maximum height above the
//! baseline reached by glyphs in this font" and `/Descent` "The maximum depth
//! below the baseline reached by glyphs in this font. The value shall be a
//! negative number", both in glyph space (thousandths of the em).

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::ffi::*;
use pdf_oxide::PdfDocument;

/// One line of text in font `/F1`, whose dictionary is `font` and whose
/// descriptor (object 6) is `descriptor` when given.
fn page(font: &str, descriptor: Option<&str>) -> Vec<u8> {
    let mut buf = b"%PDF-1.4\n".to_vec();
    let mut off = vec![0usize; 7];
    obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>",
    );
    stream(&mut buf, &mut off, 4, b"BT /F1 10 Tf 72 700 Td (Ledger) Tj ET");
    obj(&mut buf, &mut off, 5, font);
    match descriptor {
        Some(d) => obj(&mut buf, &mut off, 6, d),
        None => obj(&mut buf, &mut off, 6, "<< >>"),
    }
    write_xref(&mut buf, &off);
    buf
}

fn declared_page() -> Vec<u8> {
    page(
        "<< /Type /Font /Subtype /Type1 /BaseFont /SyntheticFace /FontDescriptor 6 0 R >>",
        Some(
            "<< /Type /FontDescriptor /FontName /SyntheticFace /Flags 32 \
             /FontBBox [0 -200 1000 800] /ItalicAngle 0 /Ascent 800 /Descent -200 \
             /CapHeight 700 /StemV 80 >>",
        ),
    )
}

fn undeclared_page() -> Vec<u8> {
    page("<< /Type /Font /Subtype /Type1 /BaseFont /SyntheticFace >>", None)
}

fn standard_page() -> Vec<u8> {
    page("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>", None)
}

fn close(a: f32, b: f32) -> bool {
    (a - b).abs() < 1e-4
}

#[test]
fn test_a_font_descriptor_gives_the_declared_ascent_and_descent() {
    let doc = PdfDocument::from_bytes(declared_page()).unwrap();
    let chars = doc.extract_chars(0).unwrap();
    let c = chars
        .iter()
        .find(|c| c.char == 'L')
        .expect("the L is extracted");
    let ascent = c.font_ascent.expect("the descriptor declares /Ascent");
    let descent = c.font_descent.expect("the descriptor declares /Descent");
    assert!(close(ascent, 0.8), "font_ascent {ascent}");
    assert!(close(descent, -0.2), "font_descent {descent}");
    // The effective values are the declared ones scaled by the font size.
    assert!(close(c.descent, -2.0), "descent {}", c.descent);
}

#[test]
fn test_a_font_without_metrics_has_no_declared_ascent_or_descent() {
    let doc = PdfDocument::from_bytes(undeclared_page()).unwrap();
    let chars = doc.extract_chars(0).unwrap();
    let c = chars
        .iter()
        .find(|c| c.char == 'L')
        .expect("the L is extracted");
    assert_eq!(c.font_ascent, None);
    assert_eq!(c.font_descent, None);
    // The effective descent is still the library's default.
    assert!(c.descent < 0.0, "descent {}", c.descent);
}

#[test]
fn test_a_standard_font_declares_its_built_in_metrics() {
    let doc = PdfDocument::from_bytes(standard_page()).unwrap();
    let chars = doc.extract_chars(0).unwrap();
    let c = chars
        .iter()
        .find(|c| c.char == 'L')
        .expect("the L is extracted");
    let ascent = c.font_ascent.expect("a standard font has built-in metrics");
    let descent = c
        .font_descent
        .expect("a standard font has built-in metrics");
    assert!(close(ascent, 0.718), "font_ascent {ascent}");
    assert!(close(descent, -0.207), "font_descent {descent}");
}

#[test]
fn test_the_c_abi_reports_declared_metrics_and_their_absence() {
    let mut out = 0.0f32;
    for (bytes, expected) in [
        (declared_page(), Some((0.8f32, -0.2f32))),
        (undeclared_page(), None),
    ] {
        let mut err = -1;
        let doc = pdf_document_open_from_bytes(bytes.as_ptr(), bytes.len(), &mut err);
        assert!(!doc.is_null(), "open: {err}");
        let list = pdf_document_extract_chars(doc, 0, &mut err);
        assert!(!list.is_null(), "extract: {err}");

        let mut code = -1;
        out = 42.0;
        let has_ascent = pdf_oxide_char_get_font_ascent(list, 0, &mut out, &mut code);
        assert_eq!(code, 0);
        match expected {
            Some((a, _)) => {
                assert!(has_ascent);
                assert!(close(out, a), "font ascent {out}");
            },
            None => {
                assert!(!has_ascent);
                assert_eq!(out, 42.0, "out is untouched when the font declares none");
            },
        }
        code = -1;
        let has_descent = pdf_oxide_char_get_font_descent(list, 0, &mut out, &mut code);
        assert_eq!(code, 0);
        match expected {
            Some((_, d)) => {
                assert!(has_descent);
                assert!(close(out, d), "font descent {out}");
            },
            None => assert!(!has_descent),
        }

        // A bad index, a null list and a null out pointer are errors.
        let n = pdf_oxide_char_count(list);
        for bad in [n, -1] {
            let mut code = 0;
            assert!(!pdf_oxide_char_get_font_ascent(list, bad, &mut out, &mut code));
            assert_ne!(code, 0);
        }
        let mut code = 0;
        assert!(!pdf_oxide_char_get_font_descent(std::ptr::null(), 0, &mut out, &mut code));
        assert_ne!(code, 0);
        code = 0;
        assert!(!pdf_oxide_char_get_font_ascent(list, 0, std::ptr::null_mut(), &mut code));
        assert_ne!(code, 0);

        pdf_oxide_char_list_free(list);
        pdf_document_free(doc);
    }
    let _ = out;
}
