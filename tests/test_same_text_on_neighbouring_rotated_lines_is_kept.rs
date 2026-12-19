//! The same text on two neighbouring lines of a rotated page is two lines,
//! not one line drawn twice.
//!
//! A spreadsheet printed landscape sets every row with a text matrix turned a
//! quarter turn, `0 -s s 0 x y Tm`, and repeats a column's value on row after
//! row: `Willow Crk. Schist` at x = 471.13, again at 459.37, 11.76 apart.
//! ISO 32000-1:2008 §9.4.4: "Both the glyph's shape and its displacement
//! (horizontal or vertical) shall be interpreted in text space", and text
//! space reaches user space through the text rendering matrix
//! `Trm = [Tfs×Th 0 0 Tfs 0 Trise] × Tm × CTM`. Under that `Tm` a run
//! advances down the page and is one line thick across it, so two rows 11.76
//! apart do not overlap at all.
//!
//! The stroke+fill filter compared runs by a box laid along x as if the run
//! were horizontal: 72 wide and one line tall. Two such boxes 11.76 apart
//! overlap by (72 − 11.76) / (72 + 11.76) = 0.72 of their union, over the 0.7
//! that marks a label drawn twice, and every other row's value was dropped.

use pdf_oxide::PdfDocument;

fn rotated_rows() -> Vec<u8> {
    let mut content = String::new();
    for x in ["471.13", "459.37", "447.61", "435.85"] {
        content.push_str(&format!(
            "BT /F1 1 Tf 0 -8.4864 8.4864 0 {x} 642.98 Tm (Willow Crk. Schist) Tj ET\n"
        ));
    }
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Rotate 270 /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}endstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            .to_string(),
    ];
    let mut pdf = b"%PDF-1.4\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    pdf.extend_from_slice(
        format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1).as_bytes(),
    );
    for off in offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
            objects.len() + 1
        )
        .as_bytes(),
    );
    pdf
}

#[test]
fn test_same_text_on_neighbouring_rotated_lines_is_kept() {
    let doc = PdfDocument::from_bytes(rotated_rows()).expect("open");
    let spans = doc.extract_spans(0).expect("spans");
    let rows = spans
        .iter()
        .filter(|s| s.text.contains("Willow Crk. Schist"))
        .count();
    assert_eq!(rows, 4, "a row's value was dropped as a duplicate: {spans:#?}");
    let text = doc.extract_text(0).expect("text");
    assert_eq!(text.matches("Willow Crk. Schist").count(), 4, "{text:?}");
}
