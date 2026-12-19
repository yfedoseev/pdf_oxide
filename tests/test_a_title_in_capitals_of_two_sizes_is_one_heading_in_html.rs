//! A title set in capitals of two sizes — a capital at the start of each
//! word and smaller capitals after it, as a small-caps face is imitated — is
//! one heading in HTML. The run after a word's smaller capitals, `-C`, is as
//! large as the title's first capital; it ended the heading, and the title
//! was split inside the word: `<h2>HEAT</h2>` and a paragraph `-CARRYING`.

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

const CONTENT: &[u8] = b"BT /F1 17.1 Tf 1 0 0 1 120 700 Tm (H) Tj /F1 13.7 Tf (EAT) Tj /F1 17.1 Tf (-C) Tj /F1 13.7 Tf (ARRYING SURFACE FLOWS) Tj ET BT /F1 10 Tf 72 660 Td 12 TL (Line 01 of the body text runs across the page in ten point type for the reader.) Tj T* (Line 02 of the body text runs across the page in ten point type for the reader.) Tj T* (Line 03 of the body text runs across the page in ten point type for the reader.) Tj T* (Line 04 of the body text runs across the page in ten point type for the reader.) Tj T* (Line 05 of the body text runs across the page in ten point type for the reader.) Tj T* (Line 06 of the body text runs across the page in ten point type for the reader.) Tj T* (Line 07 of the body text runs across the page in ten point type for the reader.) Tj T* (Line 08 of the body text runs across the page in ten point type for the reader.) Tj T* (Line 09 of the body text runs across the page in ten point type for the reader.) Tj T* (Line 10 of the body text runs across the page in ten point type for the reader.) Tj T* (Line 11 of the body text runs across the page in ten point type for the reader.) Tj T* (Line 12 of the body text runs across the page in ten point type for the reader.) Tj T* (Line 13 of the body text runs across the page in ten point type for the reader.) Tj T* (Line 14 of the body text runs across the page in ten point type for the reader.) Tj T* ET";

fn page() -> Vec<u8> {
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
    stream(&mut buf, &mut off, 4, CONTENT);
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
fn test_a_title_in_capitals_of_two_sizes_is_one_heading_in_html() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let html = doc.to_html(0, &ConversionOptions::default()).expect("html");
    let line = html
        .lines()
        .find(|l| l.contains("EAT"))
        .unwrap_or_else(|| panic!("the title is lost: {html}"));
    assert!(
        line.contains("HEAT-CARRYING SURFACE FLOWS"),
        "the title is one element, whole: {html}"
    );
}
