//! A paragraph's wrapped line joins the next with one space.
//!
//! A run that ends in a space glyph, at the end of a line, was joined to the
//! next line with a second space in markdown (`capacitance  makes`): the
//! line join added its space without looking at the one the run carried.

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

fn pdf() -> Vec<u8> {
    let content = "BT /F1 10 Tf 72 700 Td (The part's ) Tj (0.7 pF line capacitance ) Tj \
                   0 -12 Td (makes it suitable for analog interfaces.) Tj ET";
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 400 800] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>"
            .to_string(),
        format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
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
fn test_markdown_joins_a_wrapped_line_with_one_space() {
    let md = PdfDocument::from_bytes(pdf())
        .unwrap()
        .to_markdown(0, &ConversionOptions::default())
        .unwrap();
    assert!(md.contains("capacitance makes it"), "{md:?}");
}
