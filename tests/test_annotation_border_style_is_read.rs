//! An annotation's border style is read from `/BS`, or from `/Border`'s dash
//! array.
//!
//! Table 164: `/BS` gives the border's width and style and supersedes
//! `/Border`, whose optional fourth element is a dash array. The annotation
//! reader took the first three numbers of `/Border` and never read `/BS`, so a
//! dashed or beveled border read as a plain one of the wrong width.

use pdf_oxide::extractors::forms::BorderStyleType;
use pdf_oxide::PdfDocument;

fn page(annot: &str) -> Vec<u8> {
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Annots [4 0 R] >>".to_string(),
        annot.to_string(),
    ];
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    pdf.extend_from_slice(b"xref\n0 5\n0000000000 65535 f \n");
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size 5 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

#[test]
fn test_bs_gives_width_style_and_dash() {
    let doc = PdfDocument::from_bytes(page(
        "<< /Type /Annot /Subtype /Square /Rect [72 600 200 700] \
         /BS << /W 2 /S /D /D [3 2] >> /Border [0 0 1] >>",
    ))
    .unwrap();
    let bs = doc.get_annotations(0).unwrap()[0]
        .border_style
        .clone()
        .expect("no border style");
    assert_eq!(bs.width, 2.0);
    assert_eq!(bs.style, BorderStyleType::Dashed);
    assert_eq!(bs.dash_array, Some(vec![3.0, 2.0]));
}

#[test]
fn test_border_dash_array_is_read_without_bs() {
    let doc = PdfDocument::from_bytes(page(
        "<< /Type /Annot /Subtype /Square /Rect [72 600 200 700] /Border [0 0 1.5 [4 2]] >>",
    ))
    .unwrap();
    let bs = doc.get_annotations(0).unwrap()[0]
        .border_style
        .clone()
        .expect("no border style");
    assert_eq!(bs.width, 1.5);
    assert_eq!(bs.style, BorderStyleType::Dashed);
    assert_eq!(bs.dash_array, Some(vec![4.0, 2.0]));
}
