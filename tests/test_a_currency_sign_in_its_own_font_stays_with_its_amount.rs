//! A sign drawn in a font of its own, a run of one glyph and a space before
//! text set in the body font on the same baseline, is part of the line on
//! every surface: Markdown and HTML keep it as plain text does.

mod common;

use common::{build_pdf_from_objects, stream_body};
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// A page whose content stream is `content`, with Helvetica as `/F1` and
/// Times as `/F2`, both WinAnsi.
fn page_of(content: &[u8]) -> Vec<u8> {
    let objects = vec![
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
              /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> /Contents 4 0 R >>"
                .to_vec(),
        ),
        (4, 0, stream_body("", content)),
        (
            5,
            0,
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
                .to_vec(),
        ),
        (
            6,
            0,
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Times-Roman /Encoding /WinAnsiEncoding >>"
                .to_vec(),
        ),
    ];
    build_pdf_from_objects(&objects)
}

fn surfaces(pdf: Vec<u8>) -> [(&'static str, String); 3] {
    let doc = PdfDocument::from_bytes(pdf).expect("open");
    let opts = ConversionOptions::default();
    [
        ("text", doc.extract_text(0).expect("text")),
        ("markdown", doc.to_markdown(0, &opts).expect("markdown")),
        ("html", doc.to_html(0, &opts).expect("html")),
    ]
}

#[test]
fn test_a_currency_sign_in_its_own_font_stays_with_its_amount() {
    // A body line, then a line whose amounts are each preceded by a euro
    // sign set in a second font (WinAnsi code 0x80) as its own run.
    let mut content: Vec<u8> = Vec::new();
    content.extend_from_slice(
        b"BT /F1 9.06 Tf 72 720 Td (The budget line of the year is changed as follows.) Tj ET\n",
    );
    content.extend_from_slice(b"BT /F1 9.06 Tf 72 708 Td (The amount ) Tj ET\n");
    content.extend_from_slice(b"BT /F2 9.06 Tf 124.5 708 Td (\x80 ) Tj ET\n");
    content.extend_from_slice(b"BT /F1 9.06 Tf 133.6 708 Td (123.456.789 is replaced by ) Tj ET\n");
    content.extend_from_slice(b"BT /F2 9.06 Tf 239.0 708 Td (\x80 ) Tj ET\n");
    content.extend_from_slice(b"BT /F1 9.06 Tf 248.1 708 Td (987.654.321.) Tj ET\n");
    for (name, out) in &surfaces(page_of(&content)) {
        assert!(out.contains("\u{20AC} 123.456.789"), "{name}: the first sign is kept: {out:?}");
        assert!(out.contains("\u{20AC} 987.654.321"), "{name}: the second sign is kept: {out:?}");
    }
}

#[test]
fn test_section_percent_and_plus_minus_signs_in_their_own_font_stay_on_their_line() {
    // Section sign 0xA7, plus-minus 0xB1 and a percent sign, each drawn in
    // the second font as its own run on a line of body text.
    let mut content: Vec<u8> = Vec::new();
    content.extend_from_slice(b"BT /F1 10 Tf 72 720 Td (See ) Tj ET\n");
    content.extend_from_slice(b"BT /F2 10 Tf 92.8 720 Td (\xA7 ) Tj ET\n");
    content.extend_from_slice(b"BT /F1 10 Tf 100.3 720 Td (12 for a rate of 5 ) Tj ET\n");
    content.extend_from_slice(b"BT /F2 10 Tf 184.2 720 Td (\xB1 ) Tj ET\n");
    content.extend_from_slice(b"BT /F1 10 Tf 192.3 720 Td (1) Tj ET\n");
    content.extend_from_slice(b"BT /F2 10 Tf 197.9 720 Td (% ) Tj ET\n");
    content.extend_from_slice(b"BT /F1 10 Tf 208.7 720 Td (a year.) Tj ET\n");
    for (name, out) in &surfaces(page_of(&content)) {
        for sign in ['\u{A7}', '\u{B1}', '%'] {
            assert!(out.contains(sign), "{name}: {sign:?} is kept: {out:?}");
        }
    }
}
