//! The Symbol font's built-in encoding decodes by Annex D.5.
//!
//! A simple font named `Symbol` with no `/ToUnicode` has its codes read
//! through the Symbol encoding (ISO 32000-1:2008 Annex D.5). The table was
//! right for Greek and the common operators but shifted or missing across
//! 0xA0–0xFF: 0xB4 multiply came out as divide, 0xB5 proportional as
//! infinity, 0xD0 angle as degree, the whole 0xD8–0xE5 block several slots
//! off, and 0xA0 Euro, the card suits, arrows, 0xC0–0xCF (aleph, emptyset,
//! intersection, union, subset, element …) and the bracket pieces decoded to
//! nothing.

use pdf_oxide::PdfDocument;

/// One page showing `codes` in the base-14 Symbol font.
fn symbol_page(codes: &[u8]) -> Vec<u8> {
    let hex: String = codes.iter().map(|b| format!("{b:02X}")).collect();
    let content = format!("BT /F1 12 Tf 72 720 Td <{hex}> Tj ET");
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 << /Type /Font /Subtype /Type1 /BaseFont /Symbol >> >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    let n = objects.len() + 1;
    pdf.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

fn text(codes: &[u8]) -> String {
    let doc = PdfDocument::from_bytes(symbol_page(codes)).unwrap();
    doc.extract_text(0)
        .unwrap()
        .chars()
        .filter(|c| !c.is_whitespace())
        .collect()
}

#[test]
fn test_operators_and_letterlike_symbols() {
    // multiply, proportional, divide, aleph, emptyset, intersection, union,
    // element, angle, logicalnot, summation
    assert_eq!(
        text(&[0xB4, 0xB5, 0xB8, 0xC0, 0xC6, 0xC7, 0xC8, 0xCE, 0xD0, 0xD8, 0xE5]),
        "×∝÷ℵ∅∩∪∈∠¬∑"
    );
}

#[test]
fn test_euro_suits_and_arrows() {
    assert_eq!(text(&[0xA0, 0xA7, 0xA8, 0xA9, 0xAA, 0xAB, 0xAE, 0xDB, 0xDE]), "€♣♦♥♠↔→⇔⇒");
}

/// The serif and sans-serif ©®™ of the Symbol font are the same characters.
#[test]
fn test_copyright_register_trademark() {
    assert_eq!(text(&[0xD2, 0xD3, 0xD4, 0xE2, 0xE3, 0xE4]), "®©™®©™");
}

/// **The control.** Greek and the common operators were right and stay so.
#[test]
fn test_greek_and_common_operators_are_unchanged() {
    assert_eq!(text(&[0x61, 0x62, 0x44, 0x57, 0xB6, 0xB9, 0xBA, 0xBB, 0xF2]), "αβΔΩ∂≠≡≈∫");
}
