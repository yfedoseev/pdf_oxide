//! A capital kerned under the letter after it stays with its word.
//!
//! A `TJ` kern pulls the next glyph back under a capital's overhang
//! (`[(V) 80 (oltage)]`, ISO 32000-1:2008 §9.4.3): the gap between them is
//! negative, which is never a word space. Guard for the class; the same
//! word set in separate show operations, the second starting under the
//! capital's advance, reads whole as well.

mod common;

use common::{build_pdf_from_objects, stream_body};
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

fn page() -> Vec<u8> {
    // `Typical V` advances 4112/1000 em = 37.008 pt at 9 pt in Helvetica; the
    // split run starts 0.5 pt under the capital's advance.
    let content = "BT /F1 9 Tf 1 0 0 1 72 700 Tm [(Input offset V) 80 (oltage drift and V) 74 (oltage noise)] TJ ET\n\
                   BT /F1 9 Tf 1 0 0 1 72 680 Tm (Typical V) Tj ET\n\
                   BT /F1 9 Tf 1 0 0 1 108.5 680 Tm (oltage swing) Tj ET\n";
    build_pdf_from_objects(&[
        (1, 0, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, 0, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (
            3,
            0,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] \
              /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>"
                .to_vec(),
        ),
        (4, 0, stream_body("", content.as_bytes())),
        (
            5,
            0,
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
                .to_vec(),
        ),
    ])
}

fn flat(s: &str) -> String {
    let mut plain = String::new();
    let mut in_tag = false;
    for c in s.chars() {
        match c {
            '<' => in_tag = true,
            '>' if in_tag => {
                in_tag = false;
                plain.push(' ');
            },
            _ if in_tag => {},
            _ => plain.push(c),
        }
    }
    plain.split_whitespace().collect::<Vec<_>>().join(" ")
}

#[test]
fn test_a_capital_kerned_under_the_next_letter_is_read_with_its_word_on_every_surface() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let opts = ConversionOptions::default();
    for (surface, out) in [
        ("text", doc.extract_text(0).unwrap()),
        ("markdown", doc.to_markdown(0, &opts).unwrap()),
        ("html", doc.to_html(0, &opts).unwrap()),
    ] {
        let flat = flat(&out);
        assert!(
            flat.contains("Input offset Voltage drift and Voltage noise"),
            "{surface}: {flat:?}"
        );
        assert!(flat.contains("Typical Voltage swing"), "{surface}: {flat:?}");
        assert!(!flat.contains("V oltage"), "{surface}: {flat:?}");
    }
}
