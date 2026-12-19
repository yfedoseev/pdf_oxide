//! A Type 3 glyph advances by the horizontal component of its width under
//! the font matrix, even when that component is zero.
//!
//! ISO 32000-1:2008 §9.2.4: a Type 3 font's `/FontMatrix` maps glyph space to
//! text space; Table 112: when it is a rotation, only the horizontal
//! component of the transformed width is used. A matrix whose first element
//! was zero, or very small, was replaced by 0.001, so a glyph under a
//! 90-degree rotation advanced a full em instead of not at all.

use pdf_oxide::PdfDocument;

/// A page showing `AB` at 72 pt in a Type 3 font with `matrix` and widths
/// of 1000.
fn page(matrix: &str) -> Vec<u8> {
    let content = "BT /F1 72 Tf 100 100 Td (AB) Tj ET";
    let glyph = "1000 0 d0 0 0 500 500 re f";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        format!(
            "<< /Type /Font /Subtype /Type3 /FontBBox [0 0 1000 1000] /FontMatrix {matrix} \
             /CharProcs << /A 6 0 R /B 6 0 R >> /Encoding << /Type /Encoding \
             /Differences [65 /A /B] >> /FirstChar 65 /LastChar 66 /Widths [1000 1000] >>"
        ),
        format!("<< /Length {} >>\nstream\n{glyph}\nendstream", glyph.len()),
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

fn origins_x(pdf: Vec<u8>) -> Vec<f32> {
    let chars = PdfDocument::from_bytes(pdf)
        .unwrap()
        .extract_chars(0)
        .unwrap();
    chars.iter().map(|c| c.origin_x).collect()
}

#[test]
fn test_rotated_font_matrix_gives_no_horizontal_advance() {
    let x = origins_x(page("[0 0.001 -0.001 0 0 0]"));
    assert_eq!(x.len(), 2, "{x:?}");
    assert!((x[1] - x[0]).abs() < 0.01, "B starts where A did: {x:?}");
}

#[test]
fn test_ordinary_font_matrix_advances_one_em() {
    let x = origins_x(page("[0.001 0 0 0.001 0 0]"));
    assert_eq!(x.len(), 2, "{x:?}");
    assert!((x[1] - x[0] - 72.0).abs() < 0.01, "{x:?}");
}
