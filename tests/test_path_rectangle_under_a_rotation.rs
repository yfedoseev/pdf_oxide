//! A rectangle drawn under a rotating matrix keeps its four corners.
//!
//! ISO 32000-1:2008 Table 59: `x y w h re` is the moveto and three linetos
//! round its corners, closed, each transformed by the CTM. Path extraction
//! recorded the axis-aligned box spanned by the images of two opposite
//! corners, which under a rotation is a different shape.

use pdf_oxide::elements::PathOperation;
use pdf_oxide::PdfDocument;

/// A one-page document whose content stream is `content`.
fn page(content: &str) -> Vec<u8> {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R >>".to_string(),
        format!(
            "<< /Length {} >>
stream
{content}
endstream",
            content.len()
        ),
    ];
    let mut pdf = b"%PDF-1.4
"
    .to_vec();
    let mut offsets = Vec::new();
    for (i, o) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(
            format!(
                "{} 0 obj
{o}
endobj
",
                i + 1
            )
            .as_bytes(),
        );
    }
    let xref = pdf.len();
    let n = objects.len() + 1;
    pdf.extend_from_slice(
        format!(
            "xref
0 {n}
0000000000 65535 f 
"
        )
        .as_bytes(),
    );
    for off in &offsets {
        pdf.extend_from_slice(
            format!(
                "{off:010} 00000 n 
"
            )
            .as_bytes(),
        );
    }
    pdf.extend_from_slice(
        format!(
            "trailer
<< /Size {n} /Root 1 0 R >>
startxref
{xref}
%%EOF
"
        )
        .as_bytes(),
    );
    pdf
}

fn paths(content: &str) -> Vec<pdf_oxide::elements::PathContent> {
    PdfDocument::from_bytes(page(content))
        .unwrap()
        .extract_paths(0)
        .unwrap()
}

#[test]
fn test_rotated_rectangle_passes_through_all_four_corners() {
    let p = paths("q 0.7071 0.7071 -0.7071 0.7071 100 100 cm 0 0 100 50 re S Q");
    assert_eq!(p.len(), 1);
    let points: Vec<(f32, f32)> = p[0]
        .operations
        .iter()
        .filter_map(|op| match *op {
            PathOperation::MoveTo(x, y) | PathOperation::LineTo(x, y) => Some((x, y)),
            _ => None,
        })
        .collect();
    let c = std::f32::consts::FRAC_1_SQRT_2;
    let at = |x: f32, y: f32| (100.0 + c * x - c * y, 100.0 + c * x + c * y);
    for (x, y) in [(0.0, 0.0), (100.0, 0.0), (100.0, 50.0), (0.0, 50.0)] {
        let (ex, ey) = at(x, y);
        assert!(
            points
                .iter()
                .any(|&(px, py)| (px - ex).abs() < 0.01 && (py - ey).abs() < 0.01),
            "corner ({x}, {y}) → ({ex}, {ey}) missing from {points:?}"
        );
    }
    // The box covers the image of (0, 50), left of the origin's image.
    assert!(p[0].bbox.x < 100.0 - 35.0, "{:?}", p[0].bbox);
}
