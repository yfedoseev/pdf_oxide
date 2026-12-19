//! A superscript set on a line stays in its paragraph.

mod layout_support;

use layout_support::page_from_stream;
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

fn surfaces(pdf: Vec<u8>) -> Vec<(&'static str, String)> {
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let opts = ConversionOptions::default();
    vec![
        ("extract_text", doc.extract_text(0).unwrap()),
        ("text", doc.to_plain_text(0, &opts).unwrap()),
        ("markdown", doc.to_markdown(0, &opts).unwrap()),
        ("html", doc.to_html(0, &opts).unwrap()),
    ]
}

/// A guard: a citation raised by a text rise, laid where the run before it
/// ends, is one paragraph with the lines around it on every surface.
#[test]
fn test_a_raised_citation_stays_in_its_paragraph() {
    let stream = "BT /F1 10 Tf 1 0 0 1 72 700 Tm (The exchanger works by a strict one-) Tj ET\n\
BT /F1 10 Tf 1 0 0 1 72 688 Tm (to-one antiport that drives contraction 52-) Tj 3.6 Ts /F1 7 Tf (54) Tj 0 Ts /F1 10 Tf (.) Tj ET\n\
BT /F1 10 Tf 1 0 0 1 72 676 Tm (A following sentence continues the same paragraph.) Tj ET";
    for (what, out) in surfaces(page_from_stream(stream)) {
        let start = out.find("strict").expect("first line");
        let end = out.find("same paragraph").expect("last line");
        assert!(
            !out[start..end].contains("\n\n"),
            "{what} split the paragraph around the raised citation: {out:?}"
        );
        assert!(
            out.replace("<sup>", "")
                .replace("</sup>", "")
                .contains("52-54"),
            "{what}: {out:?}"
        );
    }
}
