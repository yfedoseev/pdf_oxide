//! A form's check-box marks do not set the size of its body text.
//!
//! The markdown and HTML heading levels compare each line's size with the
//! page's body size, the most common size among its runs. A check box's
//! `[ ]` or `[x]` is a field's state set at its `/DA` size (ISO 32000-1
//! §12.7.3.3), not the page's type; counted as runs, a form's many marks made
//! their size the body size, and every label set larger read as a heading.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

/// Three 12 pt labels, each beside two unchecked boxes whose `/DA` sets
/// 9 pt.
fn pdf() -> Vec<u8> {
    let content = "BT /F1 12 Tf 150 700 Td (First choice) Tj 0 -40 Td (Second choice) Tj \
                   0 -40 Td (Third choice) Tj ET";
    let mut objects = vec![
        String::new(), // catalog, written below with the field list
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        String::new(), // page, written below with the annotation list
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
    ];
    let mut refs = Vec::new();
    for (row, y) in [697, 657, 617].into_iter().enumerate() {
        for (col, x) in [100, 120].into_iter().enumerate() {
            refs.push(format!("{} 0 R", objects.len() + 1));
            objects.push(format!(
                "<< /Type /Annot /Subtype /Widget /FT /Btn /T (b{row}{col}) /V /Off /AS /Off \
                 /DA (/ZaDb 9 Tf 0 g) /Rect [{x} {y} {} {}] /P 3 0 R >>",
                x + 12,
                y + 12
            ));
        }
    }
    let refs = refs.join(" ");
    objects[0] = format!("<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [{refs}] >> >>");
    objects[2] = format!(
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 800] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> /Annots [{refs}] >>"
    );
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
fn test_labels_beside_check_boxes_are_not_headings() {
    let doc = PdfDocument::from_bytes(pdf()).unwrap();
    let md = doc.to_markdown(0, &ConversionOptions::default()).unwrap();
    assert!(md.contains("First choice") && md.contains("[ ]"), "{md}");
    assert!(!md.lines().any(|l| l.starts_with('#')), "{md}");
    let html = doc.to_html(0, &ConversionOptions::default()).unwrap();
    assert!(!html.contains("<h"), "{html}");
}
