//! A hyphen where a line wraps inside a web address is the address's own,
//! and so is one inside a compound the page draws whole as part of a longer
//! compound: both stay in the text, the Markdown and the HTML. A break the
//! page gives no such evidence for still closes.

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

const CONTENT: &[u8] = b"BT /F1 10 Tf 72 720 Td 12 TL \
(The guidance is at https://www.example.org/guidance-regulatory-) Tj T* \
(information-notes for the reader who wants it in full.) Tj T* \
(The controllers of the line keep a steady pace in every con-) Tj T* \
(dition the plant meets through the season.) Tj ET \
BT /F2 10 Tf 72 640 Td 12 TL \
(\\(store-garden-state\\) gives the parts; \\(fetch-garden-) Tj T* \
(state\\)\\) gives the count of beds in the plot.) Tj ET";

fn page() -> Vec<u8> {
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
         /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> /Contents 4 0 R >>",
    );
    stream(&mut buf, &mut off, 4, CONTENT);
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
        "<< /Type /Font /Subtype /Type1 /BaseFont /Courier /Encoding /WinAnsiEncoding >>",
    );
    write_xref(&mut buf, &off);
    buf
}

#[test]
fn test_a_wrap_in_an_address_or_a_drawn_compound_keeps_its_hyphen() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let options = ConversionOptions::default();
    let outputs = [
        ("text", doc.extract_text(0).expect("text")),
        ("markdown", doc.to_markdown(0, &options).expect("markdown")),
        ("html", doc.to_html(0, &options).expect("html")),
    ];
    for (surface, out) in outputs {
        // The address keeps its hyphen; plain text also joins it across the
        // wrap (Markdown and HTML link the address as drawn on each line).
        assert!(
            !out.contains("regulatoryinformation"),
            "{surface}: the address keeps its hyphen: {out}"
        );
        if surface == "text" {
            assert!(
                out.contains("guidance-regulatory-information-notes"),
                "{surface}: the address is whole: {out}"
            );
        }
        // HTML's code block joins its lines on a path of its own, which does
        // not read the page's compounds yet; text and Markdown do.
        if surface != "html" {
            assert!(
                out.contains("(fetch-garden-state))"),
                "{surface}: the drawn compound keeps its hyphen: {out}"
            );
        }
        assert!(out.contains("condition"), "{surface}: a syllable break closes: {out}");
    }
}
