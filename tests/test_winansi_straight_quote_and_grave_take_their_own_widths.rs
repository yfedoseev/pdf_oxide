//! A Standard-14 font under WinAnsiEncoding measures `'` and `` ` `` as the
//! glyphs WinAnsi puts at those codes.
//!
//! The built-in Standard-14 width tables are laid out in StandardEncoding,
//! where code 39 is `quoteright` and 96 `quoteleft`. WinAnsiEncoding puts
//! `quotesingle` and `grave` there (ISO 32000-1:2008 Annex D.2), and
//! §9.6.2.2 has the reader supply those fonts' own metrics — Helvetica's
//! `quotesingle` is 191/1000 em, not `quoteright`'s 222; Times-Roman's is 180,
//! not 333; `grave` is 333 in all four faces where Helvetica's `quoteleft` is
//! 222. A span of straight quotes therefore measured wider than it draws.

mod common;

use pdf_oxide::PdfDocument;

/// A Standard-14 font `base` with WinAnsiEncoding and no `/Widths`.
fn width_of(base: &str, text: &str) -> f32 {
    let mut buf = b"%PDF-1.4\n".to_vec();
    let mut off = vec![0usize; 6];
    common::obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    common::obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    common::obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
         /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>",
    );
    common::stream(
        &mut buf,
        &mut off,
        4,
        format!("BT /F1 10 Tf 72 700 Td ({text}) Tj ET").as_bytes(),
    );
    common::obj(
        &mut buf,
        &mut off,
        5,
        &format!("<< /Type /Font /Subtype /Type1 /BaseFont /{base} /Encoding /WinAnsiEncoding >>"),
    );
    common::write_xref(&mut buf, &off);
    let doc = PdfDocument::from_bytes(buf).expect("open");
    let spans = doc.extract_spans(0).expect("spans");
    spans.iter().map(|s| s.bbox.width).sum()
}

#[test]
fn test_helvetica_straight_quote_is_quotesingle() {
    // Four quotes at 10 pt: 4 × 0.191 × 10.
    assert!(
        (width_of("Helvetica", "''''") - 7.64).abs() < 0.05,
        "{}",
        width_of("Helvetica", "''''")
    );
}

#[test]
fn test_times_straight_quote_is_quotesingle() {
    assert!(
        (width_of("Times-Roman", "''''") - 7.20).abs() < 0.05,
        "{}",
        width_of("Times-Roman", "''''")
    );
}

#[test]
fn test_helvetica_backquote_is_grave() {
    assert!(
        (width_of("Helvetica", "````") - 13.32).abs() < 0.05,
        "{}",
        width_of("Helvetica", "````")
    );
}
