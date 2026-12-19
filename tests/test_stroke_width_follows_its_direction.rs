//! An extracted stroke's width under a non-uniform CTM follows its direction.
//!
//! ISO 32000-1 §8.4.3.2: the line width is in user space, so under a matrix
//! that scales x and y differently a stroke's drawn thickness depends on its
//! direction. Every stroke took one `sqrt(|det|)` width: under
//! `2 0 0 1 0 0 cm 1 w` a horizontal and a vertical line both read √2,
//! where the horizontal one is drawn 1 thick (its thickness runs along y)
//! and the vertical one 2.

use pdf_oxide::PdfDocument;

fn pdf(content: &str) -> Vec<u8> {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R >>".to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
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

fn widths(content: &str) -> Vec<f32> {
    PdfDocument::from_bytes(pdf(content))
        .unwrap()
        .extract_paths(0)
        .unwrap()
        .iter()
        .map(|p| p.stroke_width)
        .collect()
}

#[test]
fn test_a_stroke_takes_the_scale_across_it() {
    let w = widths("2 0 0 1 0 0 cm 1 w 0 10 m 10 10 l S 5 0 m 5 10 l S");
    assert_eq!(w.len(), 2, "{w:?}");
    assert!((w[0] - 1.0).abs() < 1e-4, "horizontal: {w:?}");
    assert!((w[1] - 2.0).abs() < 1e-4, "vertical: {w:?}");
}

/// **The control.** A uniform scale is the same in every direction.
#[test]
fn test_a_uniform_scale_is_unchanged() {
    let w = widths("3 0 0 3 0 0 cm 1 w 0 10 m 10 10 l S 5 0 m 5 10 l S");
    assert!(w.iter().all(|x| (x - 3.0).abs() < 1e-4), "{w:?}");
}
