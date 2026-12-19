//! A subscript stays beside the symbol it qualifies.
//!
//! A test condition such as `I_F = 50 mA` is drawn as the symbol `I`, a
//! smaller lowered `F`, then ` = 50 mA` on the symbol's baseline. Merging the
//! runs in row order joined `I` and ` = 50 mA` first — the subscript, on a
//! lower baseline, is not between them in that order — and the merged run's
//! box then covered the subscript, which was emitted after it:
//! `I = 50 mA F`.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// A page with a condition line `I` + subscript `F` + ` = 50 mA`, and a
/// second `V` + subscript `R` + ` = 10 V` beneath it.
fn page() -> Vec<u8> {
    let content = "BT /F1 8 Tf 100 700 Td (I) Tj ET\n\
                   BT /F1 5.6 Tf 102.2 698.4 Td (F) Tj ET\n\
                   BT /F1 8 Tf 105.6 700 Td ( = 50 mA) Tj ET\n\
                   BT /F1 8 Tf 100 688 Td (V) Tj ET\n\
                   BT /F1 5.6 Tf 105.3 686.4 Td (R) Tj ET\n\
                   BT /F1 8 Tf 109.3 688 Td ( = 10 V) Tj ET";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_string(),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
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

/// Each condition's characters in order: the subscript follows its symbol
/// and comes before ` = `.
fn assert_in_order(s: &str) {
    let squashed: String = s.split_whitespace().collect();
    assert!(squashed.contains("IF=50mA"), "{s:?}");
    assert!(squashed.contains("VR=10V"), "{s:?}");
}

#[test]
fn test_text_keeps_the_subscript_beside_its_symbol() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    assert_in_order(&doc.extract_text(0).unwrap());
}

#[test]
fn test_markdown_keeps_the_subscript_beside_its_symbol() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    assert_in_order(&doc.to_markdown(0, &ConversionOptions::default()).unwrap());
}
