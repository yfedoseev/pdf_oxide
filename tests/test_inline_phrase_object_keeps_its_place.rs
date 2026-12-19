//! A phrase drawn as its own text object inside a line keeps its place.
//!
//! A justified paragraph whose middle phrase is a separate text object, in
//! another font, on the same baseline: the phrase was moved after the
//! paragraph in plain text, and dropped from markdown, leaving `The  makes`.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

fn pdf() -> Vec<u8> {
    // Helvetica 10 pt: `requirements. The ` ends at x = 72 + 87.8.
    let content = "BT /F1 10 Tf 72 700 Td (level 4 requirements. The ) Tj ET \
                   BT /F2 10 Tf 175 700 Td (PART device's 0.7 pF line capacitance) Tj ET \
                   BT /F1 10 Tf 72 688 Td (makes it suitable for analog interfaces.) Tj ET";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 400 800] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>".to_string(),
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

#[test]
fn test_inline_phrase_stays_in_place_with_every_word() {
    let doc = PdfDocument::from_bytes(pdf()).unwrap();
    let words = |s: &str| {
        s.replace(['*', '\n'], " ")
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
    };
    let want = "level 4 requirements. The PART device’s 0.7 pF line capacitance makes it suitable for analog interfaces.";
    let text = doc.extract_text(0).unwrap();
    assert_eq!(words(&text), want, "{text:?}");
    let md = doc.to_markdown(0, &ConversionOptions::default()).unwrap();
    assert_eq!(words(&md), want, "{md:?}");
}
