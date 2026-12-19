//! Text shown with `'` and `"` inside an ActualText span is replaced by the
//! ActualText, as text shown with `Tj` and `TJ` is.
//!
//! ISO 32000-1:2008 §14.9.4: ActualText is "text that is an exact replacement
//! for the structure element or marked-content sequence"; the operators `'`
//! and `"` show text like `Tj` (Table 109). The extractor replaced the glyphs
//! of `Tj` and `TJ` with the open ActualText but appended those of `'` and
//! `"` as they decoded.

use pdf_oxide::PdfDocument;

fn page(content: &str) -> Vec<u8> {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 << /Type /Font /Subtype /Type1 /BaseFont /Helvetica \
         /Encoding /WinAnsiEncoding >> >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
    ];
    let mut pdf = b"%PDF-1.4\n".to_vec();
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

fn text(content: &str) -> String {
    PdfDocument::from_bytes(page(content))
        .unwrap()
        .extract_text(0)
        .unwrap()
}

#[test]
fn test_single_quote_inside_actual_text_is_replaced() {
    let t = text(
        "BT /F1 12 Tf 14 TL 72 700 Td (Line one) Tj \
         /Span << /ActualText (Replacement) >> BDC (Drawn glyphs) ' EMC ET",
    );
    assert!(t.contains("Replacement"), "{t:?}");
    assert!(!t.contains("Drawn glyphs"), "the ' glyphs were not replaced: {t:?}");
}

#[test]
fn test_double_quote_inside_actual_text_is_replaced() {
    let t = text(
        "BT /F1 12 Tf 14 TL 72 700 Td (Line one) Tj \
         /Span << /ActualText (Replacement) >> BDC 0 0 (Drawn glyphs) \" EMC ET",
    );
    assert!(t.contains("Replacement"), "{t:?}");
    assert!(!t.contains("Drawn glyphs"), "the \" glyphs were not replaced: {t:?}");
}

#[test]
fn test_tj_inside_actual_text_is_replaced() {
    // The control.
    let t = text(
        "BT /F1 12 Tf 72 700 Td /Span << /ActualText (Replacement) >> BDC \
         (Drawn glyphs) Tj EMC ET",
    );
    assert!(t.contains("Replacement") && !t.contains("Drawn glyphs"), "{t:?}");
}

#[test]
fn test_quote_operators_outside_actual_text_show_their_glyphs() {
    let t = text("BT /F1 12 Tf 14 TL 72 700 Td (Line one) Tj (Line two) ' 1 0 (Line three) \" ET");
    assert!(t.contains("Line two") && t.contains("Line three"), "{t:?}");
}
