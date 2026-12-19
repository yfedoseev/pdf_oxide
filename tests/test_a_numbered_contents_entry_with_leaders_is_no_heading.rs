//! A numbered contents entry with leader dots or a page number on its baseline
//! points at its section; it is not the section's title. Two long entries whose
//! leaders begin past the page's centre were made level-two headings. Invented
//! text.

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

const STREAM_10: &[u8] = b"BT /F1 12.9 Tf 1 0 0 1 229.00 760.00 Tm (Harbour Ledger Handbook) Tj ET\n\
    BT /F2 17 Tf 1 0 0 1 70.90 720.00 Tm (Contents) Tj ET\n\
    BT /F2 9 Tf 1 0 0 1 70.90 690.00 Tm (1 Section on the harbour work of part 1) Tj ET\n\
    BT /F2 9 Tf 1 0 0 1 514.40 690.00 Tm (11) Tj ET\n\
    BT /F1 9 Tf 1 0 0 1 85.80 673.40 Tm (1.1 Basic setup) Tj ET\n\
    BT /F1 9 Tf 1 0 0 1 156.80 673.40 Tm (. . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .) Tj ET\n\
    BT /F1 9 Tf 1 0 0 1 514.40 673.40 Tm (11) Tj ET\n\
    BT /F1 9 Tf 1 0 0 1 85.80 656.80 Tm (1.2 Optional parts) Tj ET\n\
    BT /F1 9 Tf 1 0 0 1 170.60 656.80 Tm (. . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .) Tj ET\n\
    BT /F1 9 Tf 1 0 0 1 514.40 656.80 Tm (12) Tj ET\n\
    BT /F1 9 Tf 1 0 0 1 85.80 640.20 Tm (1.3 Getting a copy) Tj ET\n\
    BT /F1 9 Tf 1 0 0 1 170.60 640.20 Tm (. . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .) Tj ET\n\
    BT /F1 9 Tf 1 0 0 1 514.40 640.20 Tm (13) Tj ET\n\
    BT /F2 9 Tf 1 0 0 1 70.90 623.60 Tm (2 Section on the harbour work of part 2) Tj ET\n\
    BT /F2 9 Tf 1 0 0 1 514.40 623.60 Tm (12) Tj ET\n\
    BT /F1 9 Tf 1 0 0 1 85.80 607.00 Tm (2.1 Working with the tide tables of the outer basin by hand) Tj ET\n\
    BT /F1 9 Tf 1 0 0 1 359.20 607.00 Tm (. . . . . . . . . . . . . . . . . . . . . . . . . . . .) Tj ET\n\
    BT /F1 9 Tf 1 0 0 1 514.40 607.00 Tm (12) Tj ET\n\
    BT /F1 9 Tf 1 0 0 1 85.80 590.40 Tm (2.2 Working with the tide tables of the outer basin by chart) Tj ET\n\
    BT /F1 9 Tf 1 0 0 1 363.80 590.40 Tm (. . . . . . . . . . . . . . . . . . . . . . . . . . . .) Tj ET\n\
    BT /F1 9 Tf 1 0 0 1 514.40 590.40 Tm (13) Tj ET\n\
    BT /F2 9 Tf 1 0 0 1 70.90 573.80 Tm (3 Section on the harbour work of part 3) Tj ET\n\
    BT /F2 9 Tf 1 0 0 1 514.40 573.80 Tm (13) Tj ET\n\
    BT /F1 9 Tf 1 0 0 1 85.80 557.20 Tm (3.1 Basic setup) Tj ET\n\
    BT /F1 9 Tf 1 0 0 1 156.80 557.20 Tm (. . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .) Tj ET\n\
    BT /F1 9 Tf 1 0 0 1 514.40 557.20 Tm (13) Tj ET\n\
    BT /F1 9 Tf 1 0 0 1 85.80 540.60 Tm (3.2 Optional parts) Tj ET\n\
    BT /F1 9 Tf 1 0 0 1 170.60 540.60 Tm (. . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .) Tj ET\n\
    BT /F1 9 Tf 1 0 0 1 514.40 540.60 Tm (14) Tj ET\n\
    BT /F1 9 Tf 1 0 0 1 85.80 524.00 Tm (3.3 Getting a copy) Tj ET\n\
    BT /F1 9 Tf 1 0 0 1 170.60 524.00 Tm (. . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .) Tj ET\n\
    BT /F1 9 Tf 1 0 0 1 514.40 524.00 Tm (15) Tj ET\n\
    BT /F2 9 Tf 1 0 0 1 70.90 507.40 Tm (4 Section on the harbour work of part 4) Tj ET\n\
    BT /F2 9 Tf 1 0 0 1 514.40 507.40 Tm (14) Tj ET\n\
    BT /F1 9 Tf 1 0 0 1 85.80 490.80 Tm (4.1 Working with the tide tables of the outer basin by hand) Tj ET\n\
    BT /F1 9 Tf 1 0 0 1 359.20 490.80 Tm (. . . . . . . . . . . . . . . . . . . . . . . . . . . .) Tj ET\n\
    BT /F1 9 Tf 1 0 0 1 514.40 490.80 Tm (14) Tj ET\n\
    BT /F1 9 Tf 1 0 0 1 85.80 474.20 Tm (4.2 Working with the tide tables of the outer basin by chart) Tj ET\n\
    BT /F1 9 Tf 1 0 0 1 363.80 474.20 Tm (. . . . . . . . . . . . . . . . . . . . . . . . . . . .) Tj ET\n\
    BT /F1 9 Tf 1 0 0 1 514.40 474.20 Tm (15) Tj ET\n";

fn document() -> Vec<u8> {
    let mut buf = Vec::new();
    let mut off = vec![0usize; 11];
    buf.extend_from_slice(b"%PDF-1.4\n");
    obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [ 9 0 R ] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
    );
    obj(
        &mut buf,
        &mut off,
        4,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>",
    );
    obj(
        &mut buf,
        &mut off,
        5,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Times-Roman /Encoding /WinAnsiEncoding >>",
    );
    obj(
        &mut buf,
        &mut off,
        6,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Times-Bold /Encoding /WinAnsiEncoding >>",
    );
    obj(
        &mut buf,
        &mut off,
        7,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Oblique /Encoding /WinAnsiEncoding >>",
    );
    obj(
        &mut buf,
        &mut off,
        8,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Courier /Encoding /WinAnsiEncoding >>",
    );
    obj(&mut buf, &mut off, 9, "<< /Type /Page /Parent 2 0 R /MediaBox [ 0 0 612 792 ] /Contents 10 0 R /Resources << /Font << /F1 3 0 R /F2 4 0 R /F3 5 0 R /F4 6 0 R /F5 7 0 R /F6 8 0 R >> >> >>");
    stream(&mut buf, &mut off, 10, STREAM_10);
    write_xref(&mut buf, &off);
    buf
}

#[test]
fn test_a_numbered_contents_entry_with_leaders_is_no_heading() {
    let doc = PdfDocument::from_bytes(document()).expect("open");
    let options = ConversionOptions::default();
    for page in 0..doc.page_count().expect("pages") {
        let md = doc.to_markdown(page, &options).expect("markdown");
        assert!(
            !md.lines()
                .any(|l| l.starts_with('#') && l.contains("Working with the tide tables")),
            "page {page}: a contents entry is no heading: {md}"
        );
        let html = doc.to_html(page, &options).expect("html");
        assert!(
            !html.contains("<h2>2.1 Working") && !html.contains("<h3>2.1 Working"),
            "page {page}: a contents entry is no heading in html: {html}"
        );
    }
}
