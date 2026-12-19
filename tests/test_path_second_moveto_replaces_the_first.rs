//! A moveto followed by another moveto starts the subpath at the second.
//!
//! ISO 32000-1:2008 §8.5.2.1: `m` begins a new subpath; a subpath of a
//! single point with nothing drawn from it is no part of what is painted.
//! Extraction kept both movetos, so the path's box reached back to a point
//! nothing was drawn from.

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
fn test_second_moveto_replaces_the_first() {
    let p = paths("0 0 m 100 100 m 110 100 l S");
    assert_eq!(p.len(), 1);
    let moves = p[0]
        .operations
        .iter()
        .filter(|op| matches!(op, PathOperation::MoveTo(..)))
        .count();
    assert_eq!(moves, 1, "{:?}", p[0].operations);
    assert!(
        (p[0].bbox.x - 100.0).abs() < 0.01 && (p[0].bbox.width - 10.0).abs() < 0.01,
        "{:?}",
        p[0].bbox
    );
}
