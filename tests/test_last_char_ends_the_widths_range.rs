//! `/LastChar` ends the codes `/Widths` covers.
//!
//! ISO 32000-1:2008 Table 111: `/Widths` holds `LastChar − FirstChar + 1`
//! widths, and a code outside `FirstChar`..`LastChar` takes the descriptor's
//! `/MissingWidth` (default 0, Table 122). A longer array was indexed past
//! `/LastChar`, so a code beyond it took the stray element as its width.

use pdf_oxide::PdfDocument;

/// A page showing `ABA` at 12 pt in a font with `/FirstChar 65 /LastChar 65
/// /Widths [600 100]` and `missing` in its descriptor.
fn page(missing: &str) -> Vec<u8> {
    let content = "BT /F1 12 Tf 100 700 Td (ABA) Tj ET";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /SynthSans /FirstChar 65 /LastChar 65 \
         /Widths [600 100] /Encoding /WinAnsiEncoding /FontDescriptor 6 0 R >>"
            .to_string(),
        format!(
            "<< /Type /FontDescriptor /FontName /SynthSans /Flags 32 /FontBBox [0 -200 1000 800] \
             /ItalicAngle 0 /Ascent 800 /Descent -200 /CapHeight 700 /StemV 80 {missing} >>"
        ),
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

/// The x origins of the three characters.
fn origins(pdf: Vec<u8>) -> Vec<f32> {
    let chars = PdfDocument::from_bytes(pdf)
        .unwrap()
        .extract_chars(0)
        .unwrap();
    chars.iter().map(|c| c.origin_x).collect()
}

#[test]
fn test_code_past_last_char_takes_missing_width_zero() {
    let x = origins(page(""));
    assert_eq!(x.len(), 3, "{x:?}");
    assert!((x[1] - x[0] - 7.2).abs() < 0.01, "A advances 600/1000 × 12: {x:?}");
    assert!((x[2] - x[1]).abs() < 0.01, "B, past /LastChar, advances 0: {x:?}");
}

#[test]
fn test_code_past_last_char_takes_the_declared_missing_width() {
    let x = origins(page("/MissingWidth 250"));
    assert_eq!(x.len(), 3, "{x:?}");
    assert!((x[2] - x[1] - 3.0).abs() < 0.01, "B advances 250/1000 × 12: {x:?}");
}
