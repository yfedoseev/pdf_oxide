//! A check box's mark stands beside the label on its line, not beside text
//! set in another direction.
//!
//! A form's margin note set upright (turned a quarter) beside a column of
//! check boxes is kept in its unturned frame, a box reaching from its origin
//! across the page, and one of its runs came to lie over the first check
//! box: the box's mark was read with the margin note and the box's own label
//! lost it. A run turned against the box is no label of it.
//!
//! The text is invented.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// A margin note in two upright runs at x 50 and 60, the second beginning
/// level with the first of two check boxes (x 73..81), each box's label
/// 16 pt to its right.
fn pdf() -> Vec<u8> {
    let content = "BT /F1 9 Tf 0 1 -1 0 50 520 Tm (Fill in by hand. Read the notes) Tj \
                   0 1 -1 0 60 601 Tm (on side two.) Tj ET \
                   BT /F1 9 Tf 1 0 0 1 97 600 Tm (Choice one) Tj ET \
                   BT /F1 9 Tf 1 0 0 1 97 560 Tm (Choice two) Tj ET \
                   BT /F1 9 Tf 1 0 0 1 97 720 Tm (Pick one of the choices below.) Tj ET";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [6 0 R 7 0 R] >> >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> /Annots [6 0 R 7 0 R] >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
        "<< /Type /Annot /Subtype /Widget /FT /Btn /T (c1) /V /Off /AS /Off \
         /DA (/ZaDb 0 Tf 0 g) /Rect [73 599 81 607] /P 3 0 R >>"
            .to_string(),
        "<< /Type /Annot /Subtype /Widget /FT /Btn /T (c2) /V /Off /AS /Off \
         /DA (/ZaDb 0 Tf 0 g) /Rect [73 559 81 567] /P 3 0 R >>"
            .to_string(),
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
fn test_a_check_box_mark_stands_by_the_label_in_its_own_direction() {
    let md = PdfDocument::from_bytes(pdf())
        .unwrap()
        .to_markdown(0, &ConversionOptions::default())
        .unwrap();
    assert!(md.contains("[ ] Choice one"), "{md}");
    assert!(md.contains("[ ] Choice two"), "{md}");
    assert!(!md.contains("[ ] on side two."), "{md}");
}
