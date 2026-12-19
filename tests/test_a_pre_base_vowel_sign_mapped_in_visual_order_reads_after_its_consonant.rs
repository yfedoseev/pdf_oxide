//! A pre-base vowel sign that a producer mapped in visual order is read
//! after its consonant, and one already in logical order is left alone.
//!
//! A Bengali vowel sign such as `ে` is written to the left of the consonant
//! it follows in logical order. Some producers draw, and map through
//! /ToUnicode, the sign's glyph before the consonant's, so the text came out
//! in visual order (`েস` for `সে`). ISO 32000-1 §9.10 makes /ToUnicode
//! authoritative for the characters, not their order; the order is the
//! extractor's to give, and it is decided by where the glyphs stand.
//! The page has three lines: `ে` then `স`; `ে`, `স`, `া` (a two-part vowel);
//! and `ক`, then `ে` kerned back to its left, then `স` set where `ক` ends —
//! logical already.
//! Expected: `সে`, `সো` and `কেস`.

use pdf_oxide::PdfDocument;

/// Bytes `A`..`D` map to `ে`, `স`, `া` and `ক`.
const TO_UNICODE: &str = "/CIDInit /ProcSet findresource begin\n12 dict begin begincmap\n\
/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def\n\
/CMapName /Synthetic-UCS def\n/CMapType 2 def\n\
1 begincodespacerange <00> <FF> endcodespacerange\n\
4 beginbfchar\n<41> <09C7>\n<42> <09B8>\n<43> <09BE>\n<44> <0995>\nendbfchar\n\
endcmap CMapName currentdict /CMap defineresource pop end end";

fn page() -> Vec<u8> {
    let content = "BT /F1 14 Tf 72 700 Td (AB) Tj ET\n\
                   BT /F1 14 Tf 72 670 Td (ABC) Tj ET\n\
                   BT /F1 14 Tf 72 640 Td [(D) 1389 (A) -722 (B)] TJ ET\n";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}endstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding \
         /ToUnicode 6 0 R >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{TO_UNICODE}\nendstream", TO_UNICODE.len()),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    let size = objects.len() + 1;
    pdf.extend_from_slice(format!("xref\n0 {size}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {size} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

#[test]
fn test_pre_base_signs_read_in_logical_order() {
    let text = PdfDocument::from_bytes(page())
        .expect("open")
        .extract_text(0)
        .expect("text");
    let lines: Vec<&str> = text
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    assert_eq!(
        lines,
        [
            "\u{09B8}\u{09C7}",
            "\u{09B8}\u{09CB}",
            "\u{0995}\u{09C7}\u{09B8}"
        ],
        "{text:?}"
    );
}
