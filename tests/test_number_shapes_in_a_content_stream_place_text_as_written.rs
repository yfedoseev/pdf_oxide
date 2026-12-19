//! Operands written in every tolerated number form (signs, leading and
//! trailing points, leading zeros, long fractions) place text exactly where
//! the plain form of the same value does.

use pdf_oxide::PdfDocument;

fn pdf_with_content(content: &str) -> Vec<u8> {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{}\nendstream", content.len(), content),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
    ];
    let mut out = b"%PDF-1.4\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n{}\nendobj\n", i + 1, body).as_bytes());
    }
    let xref = out.len();
    out.extend_from_slice(
        format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1).as_bytes(),
    );
    for off in offsets {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{}\n%%EOF\n",
            objects.len() + 1,
            xref
        )
        .as_bytes(),
    );
    out
}

fn positions(content: &str) -> Vec<(String, f32, f32)> {
    let doc = PdfDocument::from_bytes(pdf_with_content(content)).unwrap();
    let mut spans = doc.extract_spans(0).unwrap();
    spans.sort_by(|a, b| a.text.cmp(&b.text));
    spans
        .into_iter()
        .map(|s| (s.text.clone(), s.bbox.x, s.bbox.y))
        .collect()
}

#[test]
fn test_number_shapes_in_a_content_stream_place_text_as_written() {
    let plain = "BT /F1 12 Tf 1 0 0 1 72 700.5 Tm (First) Tj 0.5 0 Td 0 0 Td \
                 0 -20 Td (Second) Tj 100 0 Td (Third) Tj ET";
    let tolerant = "BT /F1 +12. Tf +1 -0 .0 1.00 +72.0 0700.500 Tm (First) Tj .5 -0.0 Td \
                    -.0 +0. Td 000 -20.000000000000 Td (Second) Tj +100.0 -.0 Td (Third) Tj ET";
    let want = positions(plain);
    assert_eq!(want.len(), 3, "{want:?}");
    assert_eq!(positions(tolerant), want);
}
